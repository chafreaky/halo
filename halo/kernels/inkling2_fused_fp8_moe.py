"""Fused FP8 MoE pipeline for frozen Inkling-2-Mini experts on SM120.

Replaces the 5-op autograd chain:
  MoEGatherPermute -> gate_up FP8 -> SoftcappedSwiGLUPacked -> down FP8 -> MoEWeightedUnpermute
with a single autograd.Function that:
1. Fuses gather + FP8 row quantization (eliminates BF16 sorted_tokens + quant_row_fp8 #1)
2. Fuses SoftcappedSwiGLU + FP8 output quantization + FP8 gate_up save (eliminates BF16 swiglu,
   quant_row_fp8 #2, and halves gate_up saved VRAM: 360 -> 180 MiB/layer)
3. Saves expert_out in FP8 for router weight-grad (halves expert_out saved VRAM: 360 -> 180 MiB/layer)
4. Fuses unpermute backward + FP8 d_expert quantization (eliminates BF16 d_expert + quant_row_fp8 #3)
5. Fuses SwiGLU backward (from FP8 gate_up) + FP8 d_gate_up quantization (eliminates BF16 d_gate_up + quant_row_fp8 #4)

Total VRAM saved on 2048x5 across 48 layers: ~17.28 GiB (360 MiB/layer)!
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp, tanh

from halo.env import env_flag
from halo.kernels.grouped_mm_fp8_sm120 import quant_row_fp8, run_grouped_mm_fp8_prequant
from halo.kernels.moe_permute import gather_reduce_rows

FUSE_FP8_MOE_PIPE = env_flag("HALO_INKLING_FP8_MOE_PIPE", True)
_FP8_DTYPE = torch.float8_e4m3fn


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_quant_mxfp4_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    q_ptr,
    s_ptr,
    n_src,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g0 = tl.program_id(1) * G_CHUNK
    h_groups: tl.constexpr = H // 32
    offs_b = g0 + tl.arange(0, G_CHUNK)
    b_mask = offs_b < h_groups
    pair_idx = tl.arange(0, 16)
    k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
    k_odd = k_even + 1
    out_k = offs_b[:, None] * 16 + pair_idx[None, :]
    acc_e = tl.zeros((G_CHUNK, 16), dtype=tl.float32)
    acc_o = tl.zeros((G_CHUNK, 16), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
        valid = src_row < n_src
        m2d = b_mask[:, None] & valid
        base = src_row * H
        xe = tl.load(src_ptr + base + k_even, mask=m2d, other=0.0).to(tl.float32)
        xo = tl.load(src_ptr + base + k_odd, mask=m2d, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        exp_i = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_s = ((254 - exp_i) << 23).to(tl.float32, bitcast=True)
        packed = _pack_e2m1x2_ptx(xe * inv_s[:, None], xo * inv_s[:, None])
        tl.store(q_ptr + src_row * (H // 2) + out_k, packed, mask=m2d)
        tl.store(s_ptr + src_row * h_groups + offs_b, exp_i.to(tl.uint8), mask=b_mask & valid)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc_e += xe * w
        acc_o += xo * w
    out_base = row * H
    tl.store(out_ptr + out_base + k_even, acc_e.to(out_ptr.dtype.element_ty), mask=b_mask[:, None])
    tl.store(out_ptr + out_base + k_odd, acc_o.to(out_ptr.dtype.element_ty), mask=b_mask[:, None])


@triton.jit
def _gather_quant_nvfp4_kernel(
    tokens_ptr,
    idx_ptr,
    q_ptr,
    s_ptr,
    inv_gscale,
    H: tl.constexpr,
    tok_stride_m,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(idx_ptr + row).to(tl.int64)
    h_groups: tl.constexpr = H // 16
    pair_idx = tl.arange(0, 8)
    tok_base = tok * tok_stride_m
    for g0 in range(0, h_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < h_groups
        k_even = offs_b[:, None] * 16 + pair_idx[None, :] * 2
        k_odd = k_even + 1
        xe = tl.load(tokens_ptr + tok_base + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        xo = tl.load(tokens_ptr + tok_base + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        s_fp8 = tl.clamp(amax / 6.0, 1e-6, 448.0).to(tl.float8e4nv)
        inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
        packed = _pack_e2m1x2_ptx(xe * inv_s[:, None], xo * inv_s[:, None])
        out_k = offs_b[:, None] * 8 + pair_idx[None, :]
        tl.store(q_ptr + row * (H // 2) + out_k, packed, mask=b_mask[:, None])
        tl.store(s_ptr + row * h_groups + offs_b, s_fp8, mask=b_mask)


@triton.jit
def _swiglu_quant_nvfp4_fwd_save_mxfp4_kernel(
    gu_ptr,
    gu_q_ptr,
    gu_s_ptr,
    out_q_ptr,
    out_s_ptr,
    inv_gscale,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    G_CHUNK: tl.constexpr,
):
    """1-pass SoftcappedSwiGLU: saves gate_up in MXFP4 (block-32) AND quantizes SwiGLU output to NVFP4 (block-16)."""
    row = tl.program_id(0).to(tl.int64)
    w_g32: tl.constexpr = W // 32
    w_g16: tl.constexpr = W // 16
    base = row * (2 * W)
    pair16 = tl.arange(0, 16)
    for g0 in range(0, w_g32, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < w_g32
        k_even = offs_b[:, None] * 32 + pair16[None, :] * 2
        k_odd = k_even + 1

        ge = tl.load(gu_ptr + base + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        go = tl.load(gu_ptr + base + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)
        ue = tl.load(gu_ptr + base + W + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        uo = tl.load(gu_ptr + base + W + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

        # Save gate_up in MXFP4 (block-32 E8M0) for backward
        g_amax = tl.maximum(tl.max(tl.abs(ge), axis=1), tl.max(tl.abs(go), axis=1))
        g_exp = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(g_amax / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        g_invs = ((254 - g_exp) << 23).to(tl.float32, bitcast=True)
        g_pk = _pack_e2m1x2_ptx(ge * g_invs[:, None], go * g_invs[:, None])

        u_amax = tl.maximum(tl.max(tl.abs(ue), axis=1), tl.max(tl.abs(uo), axis=1))
        u_exp = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(u_amax / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        u_invs = ((254 - u_exp) << 23).to(tl.float32, bitcast=True)
        u_pk = _pack_e2m1x2_ptx(ue * u_invs[:, None], uo * u_invs[:, None])

        out_k = offs_b[:, None] * 16 + pair16[None, :]
        tl.store(gu_q_ptr + row * W + out_k, g_pk, mask=b_mask[:, None])
        tl.store(gu_q_ptr + row * W + (W // 2) + out_k, u_pk, mask=b_mask[:, None])
        tl.store(gu_s_ptr + row * (2 * w_g32) + offs_b, g_exp.to(tl.uint8), mask=b_mask)
        tl.store(gu_s_ptr + row * (2 * w_g32) + w_g32 + offs_b, u_exp.to(tl.uint8), mask=b_mask)

        # Softcapped SwiGLU -> NVFP4 (block-16 FP8 E4M3) for down_proj forward
        ye = (tanh(ge * inv_gate) * gate_cap * tl.div_rn(1.0, 1.0 + exp(-ge))) * (tanh(ue * inv_up) * up_cap) * inv_gscale
        yo = (tanh(go * inv_gate) * gate_cap * tl.div_rn(1.0, 1.0 + exp(-go))) * (tanh(uo * inv_up) * up_cap) * inv_gscale
        # Split each block-32 [G_CHUNK, 16 pairs] into two block-16 [G_CHUNK, 2, 8 pairs]
        ye2 = tl.reshape(ye, (G_CHUNK, 2, 8))
        yo2 = tl.reshape(yo, (G_CHUNK, 2, 8))
        y_amax = tl.maximum(tl.max(tl.abs(ye2), axis=2), tl.max(tl.abs(yo2), axis=2))
        y_sfp8 = tl.clamp(y_amax / 6.0, 1e-6, 448.0).to(tl.float8e4nv)
        y_invs = 1.0 / tl.maximum(y_sfp8.to(tl.float32), 1e-12)
        y_pk = tl.reshape(_pack_e2m1x2_ptx(ye2 * y_invs[:, :, None], yo2 * y_invs[:, :, None]), (G_CHUNK, 16))
        tl.store(out_q_ptr + row * (W // 2) + out_k, y_pk, mask=b_mask[:, None])
        offs_s16 = offs_b[:, None] * 2 + tl.arange(0, 2)[None, :]
        tl.store(out_s_ptr + row * w_g16 + offs_s16, y_sfp8, mask=b_mask[:, None])


@triton.jit
def _gather_quant_mxfp4_kernel(
    tokens_ptr,
    idx_ptr,
    q_ptr,
    s_ptr,
    H: tl.constexpr,
    tok_stride_m,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(idx_ptr + row).to(tl.int64)
    h_groups: tl.constexpr = H // 32
    pair_idx = tl.arange(0, 16)
    tok_base = tok * tok_stride_m
    for g0 in range(0, h_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < h_groups
        k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
        k_odd = k_even + 1
        xe = tl.load(tokens_ptr + tok_base + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        xo = tl.load(tokens_ptr + tok_base + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        exp_i = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_s = ((254 - exp_i) << 23).to(tl.float32, bitcast=True)
        packed = _pack_e2m1x2_ptx(xe * inv_s[:, None], xo * inv_s[:, None])
        out_k = offs_b[:, None] * 16 + pair_idx[None, :]
        tl.store(q_ptr + row * (H // 2) + out_k, packed, mask=b_mask[:, None])
        tl.store(s_ptr + row * h_groups + offs_b, exp_i.to(tl.uint8), mask=b_mask)


@triton.jit
def _gather_quant_fp8_kernel(
    tokens_ptr,
    idx_ptr,
    q_ptr,
    s_ptr,
    H: tl.constexpr,
    tok_stride_m,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(idx_ptr + row).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(tokens_ptr + tok * tok_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(x / scale, -448.0, 448.0).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + row * H + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit
def _swiglu_quant_fp8_fwd_kernel(
    gu_ptr,
    gu_q_ptr,
    gu_s_ptr,
    out_q_ptr,
    out_s_ptr,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    base = row * (2 * W)
    g = tl.load(gu_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base + W + offs, mask=mask, other=0.0).to(tl.float32)

    # Save gate_up in FP8 (180 MiB instead of 360 MiB/layer)
    gu_amax = tl.maximum(tl.max(tl.abs(g), axis=0), tl.max(tl.abs(u), axis=0))
    gu_scale = tl.maximum(gu_amax / 448.0, 1e-12)
    inv_gu_s = 1.0 / gu_scale
    tl.store(gu_q_ptr + base + offs, tl.clamp(g * inv_gu_s, -448.0, 448.0).to(gu_q_ptr.dtype.element_ty), mask=mask)
    tl.store(gu_q_ptr + base + W + offs, tl.clamp(u * inv_gu_s, -448.0, 448.0).to(gu_q_ptr.dtype.element_ty), mask=mask)
    tl.store(gu_s_ptr + row, gu_scale)

    # Softcapped SwiGLU -> FP8 output for down_proj
    tg = tanh(g * inv_gate)
    tu = tanh(u * inv_up)
    sig = tl.div_rn(1.0, 1.0 + exp(-g))
    y = (tg * gate_cap * sig) * (tu * up_cap)
    y_masked = tl.where(mask, y, 0.0)
    y_amax = tl.max(tl.abs(y_masked), axis=0)
    y_scale = tl.maximum(y_amax / 448.0, 1e-12)
    tl.store(out_q_ptr + row * W + offs, tl.clamp(y / y_scale, -448.0, 448.0).to(out_q_ptr.dtype.element_ty), mask=mask)
    tl.store(out_s_ptr + row, y_scale)


@triton.jit
def _pack_e2m1x2_ptx(ve, vo):
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f",
        args=[ve, vo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _unpack_e2m1x2_ptx(packed):
    f16x2 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3; mov.b32 {b0, b1, b2, b3}, $1; cvt.rn.f16x2.e2m1x2 $0, b0; }",
        constraints="=r,r",
        args=[packed.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (f16x2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    hi = (f16x2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return lo, hi


@triton.jit
def _unpermute_bwd_quant_mxfp4_kernel(
    grad_out_ptr,
    exp_q_ptr,
    exp_s_ptr,
    weight_ptr,
    tok_idx_ptr,
    dexp_q_ptr,
    dexp_s_ptr,
    dweight_ptr,
    H: tl.constexpr,
    grad_out_stride,
    WEIGHT_GRAD: tl.constexpr,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(tok_idx_ptr + row).to(tl.int64)
    w = tl.load(weight_ptr + row).to(tl.float32)
    h_groups: tl.constexpr = H // 32
    pair_idx = tl.arange(0, 16)
    dot_acc = 0.0

    for g0 in range(0, h_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < h_groups
        k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
        k_odd = k_even + 1

        ge_raw = tl.load(grad_out_ptr + tok * grad_out_stride + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        go_raw = tl.load(grad_out_ptr + tok * grad_out_stride + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

        xe = ge_raw * w
        xo = go_raw * w
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        scaled_max = tl.maximum(amax / 6.0, 1e-30)
        exp_i = tl.clamp(tl.math.ceil(tl.math.log2(scaled_max)) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_scale = ((254 - exp_i) << 23).to(tl.float32, bitcast=True)
        packed = _pack_e2m1x2_ptx(xe * inv_scale[:, None], xo * inv_scale[:, None])
        out_k = offs_b[:, None] * 16 + pair_idx[None, :]
        tl.store(dexp_q_ptr + row * (H // 2) + out_k, packed, mask=b_mask[:, None])
        tl.store(dexp_s_ptr + row * h_groups + offs_b, exp_i.to(tl.uint8), mask=b_mask)

        if WEIGHT_GRAD:
            ep = tl.load(exp_q_ptr + row * (H // 2) + out_k, mask=b_mask[:, None], other=0)
            es_i = tl.load(exp_s_ptr + row * h_groups + offs_b, mask=b_mask, other=0).to(tl.int32)
            es = (es_i << 23).to(tl.float32, bitcast=True)
            ye_u, yo_u = _unpack_e2m1x2_ptx(ep)
            ye = ye_u * es[:, None]
            yo = yo_u * es[:, None]
            dot_acc += tl.sum(tl.where(b_mask[:, None], ge_raw * ye + go_raw * yo, 0.0))

    if WEIGHT_GRAD:
        tl.store(dweight_ptr + row, dot_acc)


@triton.jit
def _swiglu_bwd_fp8_to_mxfp4_kernel(
    gu_q_ptr,
    gu_s_ptr,
    dy_ptr,
    dgu_q_ptr,
    dgu_s_ptr,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w_groups: tl.constexpr = W // 32
    pair_idx = tl.arange(0, 16)
    gu_s = tl.load(gu_s_ptr + row).to(tl.float32)
    base_in = row * (2 * W)
    base_q = row * W
    base_s = row * (2 * w_groups)

    for g0 in range(0, w_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < w_groups
        k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
        k_odd = k_even + 1

        ge = tl.load(gu_q_ptr + base_in + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32) * gu_s
        go = tl.load(gu_q_ptr + base_in + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32) * gu_s
        ue = tl.load(gu_q_ptr + base_in + W + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32) * gu_s
        uo = tl.load(gu_q_ptr + base_in + W + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32) * gu_s
        dye = tl.load(dy_ptr + row * W + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        dyo = tl.load(dy_ptr + row * W + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

        tge = tanh(ge * inv_gate)
        tgo = tanh(go * inv_gate)
        tue = tanh(ue * inv_up)
        tuo = tanh(uo * inv_up)
        sige = tl.div_rn(1.0, 1.0 + exp(-ge))
        sigo = tl.div_rn(1.0, 1.0 + exp(-go))

        gate_cape = tge * gate_cap
        gate_capo = tgo * gate_cap
        up_cape = tue * up_cap
        up_capo = tuo * up_cap

        dge = dye * up_cape * ((1.0 - tge * tge) * sige + gate_cape * sige * (1.0 - sige))
        dgo = dyo * up_capo * ((1.0 - tgo * tgo) * sigo + gate_capo * sigo * (1.0 - sigo))
        due = dye * (gate_cape * sige) * (1.0 - tue * tue)
        duo = dyo * (gate_capo * sigo) * (1.0 - tuo * tuo)

        # Quantize dg block-32
        amax_g = tl.maximum(tl.max(tl.abs(dge), axis=1), tl.max(tl.abs(dgo), axis=1))
        exp_g = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_g / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_sg = ((254 - exp_g) << 23).to(tl.float32, bitcast=True)
        pk_g = _pack_e2m1x2_ptx(dge * inv_sg[:, None], dgo * inv_sg[:, None])

        # Quantize du block-32
        amax_u = tl.maximum(tl.max(tl.abs(due), axis=1), tl.max(tl.abs(duo), axis=1))
        exp_u = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_u / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_su = ((254 - exp_u) << 23).to(tl.float32, bitcast=True)
        pk_u = _pack_e2m1x2_ptx(due * inv_su[:, None], duo * inv_su[:, None])

        out_k = offs_b[:, None] * 16 + pair_idx[None, :]
        tl.store(dgu_q_ptr + base_q + out_k, pk_g, mask=b_mask[:, None])
        tl.store(dgu_q_ptr + base_q + (W // 2) + out_k, pk_u, mask=b_mask[:, None])
        tl.store(dgu_s_ptr + base_s + offs_b, exp_g.to(tl.uint8), mask=b_mask)
        tl.store(dgu_s_ptr + base_s + w_groups + offs_b, exp_u.to(tl.uint8), mask=b_mask)


@triton.jit
def _swiglu_quant_fp8_fwd_save_mxfp4_kernel(
    gu_ptr,
    gu_q_ptr,
    gu_s_ptr,
    out_q_ptr,
    out_s_ptr,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w_groups: tl.constexpr = W // 32
    offs_b = tl.arange(0, BLOCK_G)
    b_mask = offs_b < w_groups
    pair_idx = tl.arange(0, 16)
    base_in = row * (2 * W)
    base_q = row * W
    base_s = row * (2 * w_groups)

    k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
    k_odd = k_even + 1

    ge = tl.load(gu_ptr + base_in + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
    go = tl.load(gu_ptr + base_in + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)
    ue = tl.load(gu_ptr + base_in + W + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
    uo = tl.load(gu_ptr + base_in + W + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

    amax_g = tl.maximum(tl.max(tl.abs(ge), axis=1), tl.max(tl.abs(go), axis=1))
    exp_g = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_g / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
    inv_sg = ((254 - exp_g) << 23).to(tl.float32, bitcast=True)
    pk_g = _pack_e2m1x2_ptx(ge * inv_sg[:, None], go * inv_sg[:, None])

    amax_u = tl.maximum(tl.max(tl.abs(ue), axis=1), tl.max(tl.abs(uo), axis=1))
    exp_u = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_u / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
    inv_su = ((254 - exp_u) << 23).to(tl.float32, bitcast=True)
    pk_u = _pack_e2m1x2_ptx(ue * inv_su[:, None], uo * inv_su[:, None])

    out_k = offs_b[:, None] * 16 + pair_idx[None, :]
    tl.store(gu_q_ptr + base_q + out_k, pk_g, mask=b_mask[:, None])
    tl.store(gu_q_ptr + base_q + (W // 2) + out_k, pk_u, mask=b_mask[:, None])
    tl.store(gu_s_ptr + base_s + offs_b, exp_g.to(tl.uint8), mask=b_mask)
    tl.store(gu_s_ptr + base_s + w_groups + offs_b, exp_u.to(tl.uint8), mask=b_mask)

    ye = (tanh(ge * inv_gate) * gate_cap * tl.div_rn(1.0, 1.0 + exp(-ge))) * (tanh(ue * inv_up) * up_cap)
    yo = (tanh(go * inv_gate) * gate_cap * tl.div_rn(1.0, 1.0 + exp(-go))) * (tanh(uo * inv_up) * up_cap)
    y_amax = tl.maximum(
        tl.max(tl.where(b_mask[:, None], tl.abs(ye), 0.0)),
        tl.max(tl.where(b_mask[:, None], tl.abs(yo), 0.0)),
    )
    y_scale = tl.maximum(y_amax / 448.0, 1e-12)
    inv_ys = 1.0 / y_scale
    tl.store(out_s_ptr + row, y_scale)
    tl.store(out_q_ptr + row * W + k_even, tl.clamp(ye * inv_ys, -448.0, 448.0).to(out_q_ptr.dtype.element_ty), mask=b_mask[:, None])
    tl.store(out_q_ptr + row * W + k_odd, tl.clamp(yo * inv_ys, -448.0, 448.0).to(out_q_ptr.dtype.element_ty), mask=b_mask[:, None])


@triton.jit
def _swiglu_bwd_mxfp4_to_mxfp4_kernel(
    gu_q_ptr,
    gu_s_ptr,
    dy_ptr,
    dgu_q_ptr,
    dgu_s_ptr,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w_groups: tl.constexpr = W // 32
    pair_idx = tl.arange(0, 16)
    base_q = row * W
    base_s = row * (2 * w_groups)

    for g0 in range(0, w_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < w_groups
        k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
        k_odd = k_even + 1
        out_k = offs_b[:, None] * 16 + pair_idx[None, :]

        gp = tl.load(gu_q_ptr + base_q + out_k, mask=b_mask[:, None], other=0)
        gs = (tl.load(gu_s_ptr + base_s + offs_b, mask=b_mask, other=0).to(tl.int32) << 23).to(tl.float32, bitcast=True)
        up = tl.load(gu_q_ptr + base_q + (W // 2) + out_k, mask=b_mask[:, None], other=0)
        us = (tl.load(gu_s_ptr + base_s + w_groups + offs_b, mask=b_mask, other=0).to(tl.int32) << 23).to(tl.float32, bitcast=True)

        ge_u, go_u = _unpack_e2m1x2_ptx(gp)
        ue_u, uo_u = _unpack_e2m1x2_ptx(up)
        ge = ge_u * gs[:, None]
        go = go_u * gs[:, None]
        ue = ue_u * us[:, None]
        uo = uo_u * us[:, None]

        dye = tl.load(dy_ptr + row * W + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
        dyo = tl.load(dy_ptr + row * W + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

        tge = tanh(ge * inv_gate)
        tgo = tanh(go * inv_gate)
        tue = tanh(ue * inv_up)
        tuo = tanh(uo * inv_up)
        sige = tl.div_rn(1.0, 1.0 + exp(-ge))
        sigo = tl.div_rn(1.0, 1.0 + exp(-go))

        gate_cape = tge * gate_cap
        gate_capo = tgo * gate_cap
        up_cape = tue * up_cap
        up_capo = tuo * up_cap

        dge = dye * up_cape * ((1.0 - tge * tge) * sige + gate_cape * sige * (1.0 - sige))
        dgo = dyo * up_capo * ((1.0 - tgo * tgo) * sigo + gate_capo * sigo * (1.0 - sigo))
        due = dye * (gate_cape * sige) * (1.0 - tue * tue)
        duo = dyo * (gate_capo * sigo) * (1.0 - tuo * tuo)

        amax_g = tl.maximum(tl.max(tl.abs(dge), axis=1), tl.max(tl.abs(dgo), axis=1))
        exp_g = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_g / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_sg = ((254 - exp_g) << 23).to(tl.float32, bitcast=True)
        pk_g = _pack_e2m1x2_ptx(dge * inv_sg[:, None], dgo * inv_sg[:, None])

        amax_u = tl.maximum(tl.max(tl.abs(due), axis=1), tl.max(tl.abs(duo), axis=1))
        exp_u = tl.clamp(tl.math.ceil(tl.math.log2(tl.maximum(amax_u / 6.0, 1e-30))) + 127.0, 1.0, 254.0).to(tl.int32)
        inv_su = ((254 - exp_u) << 23).to(tl.float32, bitcast=True)
        pk_u = _pack_e2m1x2_ptx(due * inv_su[:, None], duo * inv_su[:, None])

        tl.store(dgu_q_ptr + base_q + out_k, pk_g, mask=b_mask[:, None])
        tl.store(dgu_q_ptr + base_q + (W // 2) + out_k, pk_u, mask=b_mask[:, None])
        tl.store(dgu_s_ptr + base_s + offs_b, exp_g.to(tl.uint8), mask=b_mask)
        tl.store(dgu_s_ptr + base_s + w_groups + offs_b, exp_u.to(tl.uint8), mask=b_mask)


@triton.jit
def _unpermute_bwd_quant_fp8_kernel(
    grad_out_ptr,
    exp_q_ptr,
    exp_s_ptr,
    weight_ptr,
    tok_idx_ptr,
    dexp_q_ptr,
    dexp_s_ptr,
    dweight_ptr,
    H: tl.constexpr,
    grad_out_stride,
    WEIGHT_GRAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(tok_idx_ptr + row).to(tl.int64)
    w = tl.load(weight_ptr + row).to(tl.float32)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    grad = tl.load(grad_out_ptr + tok * grad_out_stride + offs, mask=mask, other=0.0).to(tl.float32)
    ge = grad * w
    ge_masked = tl.where(mask, ge, 0.0)
    amax = tl.max(tl.abs(ge_masked), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(dexp_q_ptr + row * H + offs, tl.clamp(ge / scale, -448.0, 448.0).to(dexp_q_ptr.dtype.element_ty), mask=mask)
    tl.store(dexp_s_ptr + row, scale)
    if WEIGHT_GRAD:
        yq = tl.load(exp_q_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        ys = tl.load(exp_s_ptr + row).to(tl.float32)
        dot = tl.sum(tl.where(mask, grad * (yq * ys), 0.0), axis=0)
        tl.store(dweight_ptr + row, dot)


@triton.jit
def _swiglu_bwd_fp8_to_fp8_kernel(
    gu_q_ptr,
    gu_s_ptr,
    dy_ptr,
    dgu_q_ptr,
    dgu_s_ptr,
    W: tl.constexpr,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W
    base = row * (2 * W)
    gu_s = tl.load(gu_s_ptr + row).to(tl.float32)
    g = tl.load(gu_q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) * gu_s
    u = tl.load(gu_q_ptr + base + W + offs, mask=mask, other=0.0).to(tl.float32) * gu_s
    dy = tl.load(dy_ptr + row * W + offs, mask=mask, other=0.0).to(tl.float32)

    tg = tanh(g * inv_gate)
    tu = tanh(u * inv_up)
    sig = tl.div_rn(1.0, 1.0 + exp(-g))
    capped_g = tg * gate_cap
    capped_u = tu * up_cap
    activated = capped_g * sig
    da = dy * capped_u
    dg = (da * sig * gate_cap) * (1.0 - tg * tg) * inv_gate + (da * capped_g) * (1.0 - sig) * sig
    du = (dy * activated * up_cap) * (1.0 - tu * tu) * inv_up

    dg_m = tl.where(mask, dg, 0.0)
    du_m = tl.where(mask, du, 0.0)
    amax = tl.maximum(tl.max(tl.abs(dg_m), axis=0), tl.max(tl.abs(du_m), axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_s = 1.0 / scale
    tl.store(dgu_q_ptr + base + offs, tl.clamp(dg * inv_s, -448.0, 448.0).to(dgu_q_ptr.dtype.element_ty), mask=mask)
    tl.store(dgu_q_ptr + base + W + offs, tl.clamp(du * inv_s, -448.0, 448.0).to(dgu_q_ptr.dtype.element_ty), mask=mask)
    tl.store(dgu_s_ptr + row, scale)


class _FusedFP8InklingMoE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        gate_up_w: torch.Tensor,
        gate_up_ws: torch.Tensor,
        down_w: torch.Tensor,
        down_ws: torch.Tensor,
        caps: tuple[float, float],
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        tokens_c = tokens.contiguous()
        weights_c = sorted_weights.to(output_dtype).contiguous()
        tok_idx_c = sorted_token_idx.contiguous()
        inv_map_c = inv_map.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        n_sorted = tok_idx_c.shape[0]
        H = tokens_c.shape[-1]
        W = getattr(down_w, "_halo_orig_k", down_w.shape[1])

        if n_sorted == 0:
            out = torch.zeros((inv_map_c.shape[0], H), device=tokens.device, dtype=output_dtype)
            ctx.empty = True
            return out
        ctx.empty = False

        # 1 & 2. Fused gather + quant + gate_up Grouped GEMM (NVFP4, MXFP4, or FP8) -> gate_up [M, 2W]
        gu_nv_q = getattr(gate_up_w, "_halo_nvfp4_fwd_q", None)
        gu_fwd_q = getattr(gate_up_w, "_halo_mxfp4_fwd_q", None)
        if gu_nv_q is not None:
            from halo.kernels.grouped_mm_nvfp4_sm120 import run_grouped_mm_nvfp4_prequant  # noqa: PLC0415

            gscale_tok = 1.0 / 16.0
            sorted_q = torch.empty((n_sorted, H // 2), device=tokens.device, dtype=torch.uint8)
            sorted_s = torch.empty((n_sorted, H // 16), device=tokens.device, dtype=_FP8_DTYPE)
            _gather_quant_nvfp4_kernel[(n_sorted,)](
                tokens_c, tok_idx_c, sorted_q, sorted_s, 1.0 / gscale_tok, H=H, tok_stride_m=tokens_c.stride(0), G_CHUNK=32, num_warps=4
            )
            gate_up = run_grouped_mm_nvfp4_prequant(
                sorted_q,
                sorted_s,
                gscale_tok,
                gu_nv_q,
                getattr(gate_up_w, "_halo_nvfp4_fwd_s"),
                getattr(gate_up_w, "_halo_nvfp4_fwd_gs"),
                offs_i32,
                out_dtype=output_dtype,
            )
            del sorted_q, sorted_s
        elif gu_fwd_q is not None:
            from halo.kernels.grouped_mm_mxfp4_sm120 import run_grouped_mm_mxfp4_prequant  # noqa: PLC0415

            sorted_q = torch.empty((n_sorted, H // 2), device=tokens.device, dtype=torch.uint8)
            sorted_s = torch.empty((n_sorted, H // 32), device=tokens.device, dtype=torch.uint8)
            _gather_quant_mxfp4_kernel[(n_sorted,)](
                tokens_c, tok_idx_c, sorted_q, sorted_s, H=H, tok_stride_m=tokens_c.stride(0), G_CHUNK=16, num_warps=4
            )
            gate_up = run_grouped_mm_mxfp4_prequant(
                sorted_q, sorted_s, gu_fwd_q, getattr(gate_up_w, "_halo_mxfp4_fwd_s"), offs_i32, out_dtype=output_dtype
            )
            del sorted_q, sorted_s
        else:
            sorted_q = torch.empty((n_sorted, H), device=tokens.device, dtype=_FP8_DTYPE)
            sorted_s = torch.empty((n_sorted,), device=tokens.device, dtype=torch.float32)
            bh = triton.next_power_of_2(H)
            _gather_quant_fp8_kernel[(n_sorted,)](
                tokens_c, tok_idx_c, sorted_q, sorted_s, H=H, tok_stride_m=tokens_c.stride(0), BLOCK_H=bh, num_warps=(8 if bh >= 4096 else 4)
            )
            gate_up = run_grouped_mm_fp8_prequant(sorted_q, sorted_s, gate_up_w, gate_up_ws, offs_i32, out_dtype=output_dtype)
            del sorted_q, sorted_s

        # 3 & 4. Fused SoftcappedSwiGLU + down Grouped GEMM (NVFP4 or FP8) -> expert_out [M, H]
        use_mxfp4_bwd = (
            getattr(down_w, "_halo_mxfp4_bwd_q", None) is not None
            and getattr(gate_up_w, "_halo_mxfp4_bwd_q", None) is not None
        )
        dn_nv_q = getattr(down_w, "_halo_nvfp4_fwd_q", None)
        if dn_nv_q is not None and use_mxfp4_bwd:
            from halo.kernels.grouped_mm_nvfp4_sm120 import run_grouped_mm_nvfp4_prequant  # noqa: PLC0415

            gscale_sw = 1.0
            gu_q = torch.empty((n_sorted, W), device=tokens.device, dtype=torch.uint8)
            gu_s = torch.empty((n_sorted, (2 * W) // 32), device=tokens.device, dtype=torch.uint8)
            sw_q = torch.empty((n_sorted, W // 2), device=tokens.device, dtype=torch.uint8)
            sw_s = torch.empty((n_sorted, W // 16), device=tokens.device, dtype=_FP8_DTYPE)
            _swiglu_quant_nvfp4_fwd_save_mxfp4_kernel[(n_sorted,)](
                gate_up,
                gu_q,
                gu_s,
                sw_q,
                sw_s,
                1.0 / gscale_sw,
                W=W,
                gate_cap=caps[0],
                up_cap=caps[1],
                inv_gate=1.0 / caps[0],
                inv_up=1.0 / caps[1],
                G_CHUNK=16,
                num_warps=4,
            )
            del gate_up
            expert_out = run_grouped_mm_nvfp4_prequant(
                sw_q,
                sw_s,
                gscale_sw,
                dn_nv_q,
                getattr(down_w, "_halo_nvfp4_fwd_s"),
                getattr(down_w, "_halo_nvfp4_fwd_gs"),
                offs_i32,
                out_dtype=output_dtype,
            )
            del sw_q, sw_s
        else:
            sw_q = torch.empty((n_sorted, W), device=tokens.device, dtype=_FP8_DTYPE)
            sw_s = torch.empty((n_sorted,), device=tokens.device, dtype=torch.float32)
            if use_mxfp4_bwd:
                gu_q = torch.empty((n_sorted, W), device=tokens.device, dtype=torch.uint8)
                gu_s = torch.empty((n_sorted, (2 * W) // 32), device=tokens.device, dtype=torch.uint8)
                bg = triton.next_power_of_2(W // 32)
                _swiglu_quant_fp8_fwd_save_mxfp4_kernel[(n_sorted,)](
                    gate_up,
                    gu_q,
                    gu_s,
                    sw_q,
                    sw_s,
                    W=W,
                    gate_cap=caps[0],
                    up_cap=caps[1],
                    inv_gate=1.0 / caps[0],
                    inv_up=1.0 / caps[1],
                    BLOCK_G=bg,
                    num_warps=4,
                )
            else:
                gu_q = torch.empty((n_sorted, 2 * W), device=tokens.device, dtype=_FP8_DTYPE)
                gu_s = torch.empty((n_sorted,), device=tokens.device, dtype=torch.float32)
                bw = triton.next_power_of_2(W)
                _swiglu_quant_fp8_fwd_kernel[(n_sorted,)](
                    gate_up,
                    gu_q,
                    gu_s,
                    sw_q,
                    sw_s,
                    W=W,
                    gate_cap=caps[0],
                    up_cap=caps[1],
                    inv_gate=1.0 / caps[0],
                    inv_up=1.0 / caps[1],
                    BLOCK_W=bw,
                    num_warps=(8 if bw >= 4096 else 4),
                )
            del gate_up
            expert_out = run_grouped_mm_fp8_prequant(sw_q, sw_s, down_w, down_ws, offs_i32, out_dtype=output_dtype)
            del sw_q, sw_s

        # 5. Weighted unpermute -> out [N, H] + save expert_out (fused 1-pass MXFP4 quant if active)
        weight_grad = ctx.needs_input_grad[1]
        if weight_grad and use_mxfp4_bwd and H % 32 == 0 and expert_out.is_contiguous():
            n_out, top_k = inv_map_c.shape
            out = torch.empty((n_out, H), device=expert_out.device, dtype=expert_out.dtype)
            exp_q = torch.empty((n_sorted, H // 2), device=expert_out.device, dtype=torch.uint8)
            exp_s = torch.empty((n_sorted, H // 32), device=expert_out.device, dtype=torch.uint8)
            g_chunk = 32
            _gather_reduce_quant_mxfp4_kernel[(n_out, triton.cdiv(H // 32, g_chunk))](
                expert_out,
                weights_c,
                inv_map_c,
                out,
                exp_q,
                exp_s,
                n_sorted,
                H=H,
                TOP_K=top_k,
                G_CHUNK=g_chunk,
                num_warps=4,
            )
        else:
            out = gather_reduce_rows(expert_out, inv_map_c, weights_c)
            if weight_grad:
                if use_mxfp4_bwd:
                    from halo.kernels.grouped_mm_mxfp4_sm120 import quant_mxfp4  # noqa: PLC0415

                    exp_q, exp_s = quant_mxfp4(expert_out)
                else:
                    exp_q, exp_s = quant_row_fp8(expert_out)
            else:
                exp_q, exp_s = None, None
        del expert_out

        ctx.save_for_backward(
            gu_q, gu_s, exp_q, exp_s, weights_c, tok_idx_c, inv_map_c, offs_i32, gate_up_w, gate_up_ws, down_w, down_ws
        )
        ctx.weight_grad = weight_grad
        ctx.use_mxfp4_bwd = use_mxfp4_bwd
        ctx.caps = caps
        ctx.output_dtype = output_dtype
        ctx.in_weight_dtype = sorted_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            return (torch.zeros_like(grad_out), None, None, None, None, None, None, None, None, None, None)
        (
            gu_q, gu_s, exp_q, exp_s, weights_c, tok_idx_c, inv_map_c, offs_i32, gate_up_w, gate_up_ws, down_w, down_ws
        ) = ctx.saved_tensors
        grad_out_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        n_sorted = tok_idx_c.shape[0]
        H = grad_out_c.shape[-1]
        W = getattr(down_w, "_halo_orig_k", down_w.shape[1])
        caps = ctx.caps

        if ctx.use_mxfp4_bwd:
            from halo.kernels.grouped_mm_mxfp4_sm120 import run_grouped_mm_mxfp4_prequant  # noqa: PLC0415

            # 1. Fused unpermute backward + direct MXFP4 d_expert quant (reads MXFP4 expert_out!)
            dexp_q = torch.empty((n_sorted, H // 2), device=grad_out.device, dtype=torch.uint8)
            dexp_s = torch.empty((n_sorted, H // 32), device=grad_out.device, dtype=torch.uint8)
            dweight = torch.empty((n_sorted,), device=grad_out.device, dtype=torch.float32) if ctx.weight_grad else dexp_q
            _unpermute_bwd_quant_mxfp4_kernel[(n_sorted,)](
                grad_out_c,
                exp_q if ctx.weight_grad else dexp_q,
                exp_s if ctx.weight_grad else dexp_s,
                weights_c,
                tok_idx_c,
                dexp_q,
                dexp_s,
                dweight,
                H=H,
                grad_out_stride=grad_out_c.stride(0),
                WEIGHT_GRAD=ctx.weight_grad,
                G_CHUNK=16,
                num_warps=4,
            )

            # 2. down_proj backward (TMA MXFP4, 1,096 TF/s) -> d_swiglu [M, W]
            d_swiglu = run_grouped_mm_mxfp4_prequant(
                dexp_q,
                dexp_s,
                getattr(down_w, "_halo_mxfp4_bwd_q"),
                getattr(down_w, "_halo_mxfp4_bwd_s"),
                offs_i32,
                out_dtype=ctx.output_dtype,
            )
            del dexp_q, dexp_s

            # 3. Fused SwiGLU backward (from MXFP4 gate_up) -> direct MXFP4 d_gate_up [M, W]
            dgu_q = torch.empty((n_sorted, W), device=grad_out.device, dtype=torch.uint8)
            dgu_s = torch.empty((n_sorted, (2 * W) // 32), device=grad_out.device, dtype=torch.uint8)
            _swiglu_bwd_mxfp4_to_mxfp4_kernel[(n_sorted,)](
                gu_q,
                gu_s,
                d_swiglu,
                dgu_q,
                dgu_s,
                W=W,
                gate_cap=caps[0],
                up_cap=caps[1],
                inv_gate=1.0 / caps[0],
                inv_up=1.0 / caps[1],
                G_CHUNK=8,
                num_warps=4,
            )
            del d_swiglu

            # 4. gate_up_proj backward (TMA MXFP4, 1,096 TF/s) -> d_sorted [M, H]
            d_sorted = run_grouped_mm_mxfp4_prequant(
                dgu_q,
                dgu_s,
                getattr(gate_up_w, "_halo_mxfp4_bwd_q"),
                getattr(gate_up_w, "_halo_mxfp4_bwd_s"),
                offs_i32,
                out_dtype=ctx.output_dtype,
            )
            del dgu_q, dgu_s
        else:
            # 1. Fused unpermute backward + FP8 d_expert quant
            dexp_q = torch.empty((n_sorted, H), device=grad_out.device, dtype=_FP8_DTYPE)
            dexp_s = torch.empty((n_sorted,), device=grad_out.device, dtype=torch.float32)
            dweight = torch.empty((n_sorted,), device=grad_out.device, dtype=torch.float32) if ctx.weight_grad else dexp_s
            bh = triton.next_power_of_2(H)
            _unpermute_bwd_quant_fp8_kernel[(n_sorted,)](
                grad_out_c,
                exp_q if ctx.weight_grad else dexp_q,
                exp_s if ctx.weight_grad else dexp_s,
                weights_c,
                tok_idx_c,
                dexp_q,
                dexp_s,
                dweight,
                H=H,
                grad_out_stride=grad_out_c.stride(0),
                WEIGHT_GRAD=ctx.weight_grad,
                BLOCK_H=bh,
                num_warps=(8 if bh >= 4096 else 4),
            )

            # 2. down_proj backward (NT TMA FP8) -> d_swiglu [M, W]
            d_swiglu = run_grouped_mm_fp8_prequant(
                dexp_q, dexp_s, down_w.transpose(-2, -1), down_ws, offs_i32, out_dtype=ctx.output_dtype
            )
            del dexp_q, dexp_s

            # 3. Fused SwiGLU backward (from FP8 gate_up) -> FP8 d_gate_up [M, 2W]
            dgu_q = torch.empty((n_sorted, 2 * W), device=grad_out.device, dtype=_FP8_DTYPE)
            dgu_s = torch.empty((n_sorted,), device=grad_out.device, dtype=torch.float32)
            bw = triton.next_power_of_2(W)
            _swiglu_bwd_fp8_to_fp8_kernel[(n_sorted,)](
                gu_q,
                gu_s,
                d_swiglu,
                dgu_q,
                dgu_s,
                W=W,
                gate_cap=caps[0],
                up_cap=caps[1],
                inv_gate=1.0 / caps[0],
                inv_up=1.0 / caps[1],
                BLOCK_W=bw,
                num_warps=(8 if bw >= 4096 else 4),
            )
            del d_swiglu

            # 4. gate_up_proj backward (NT TMA FP8) -> d_sorted [M, H]
            d_sorted = run_grouped_mm_fp8_prequant(
                dgu_q, dgu_s, gate_up_w.transpose(-2, -1), gate_up_ws, offs_i32, out_dtype=ctx.output_dtype
            )
            del dgu_q, dgu_s

        # 5. Gather-reduce backward -> d_tokens [N, H]
        d_tokens = gather_reduce_rows(d_sorted, inv_map_c)
        del d_sorted
        grad_w = dweight.to(ctx.in_weight_dtype) if ctx.weight_grad else None
        return d_tokens, grad_w, None, None, None, None, None, None, None, None, None


def fused_fp8_inkling_moe(
    tokens: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    gate_up_w: torch.Tensor,
    gate_up_ws: torch.Tensor,
    down_w: torch.Tensor,
    down_ws: torch.Tensor,
    caps: tuple[float, float],
    output_dtype: torch.dtype,
) -> torch.Tensor:
    return _FusedFP8InklingMoE.apply(
        tokens, sorted_weights, sorted_token_idx, inv_map, offs, gate_up_w, gate_up_ws, down_w, down_ws, caps, output_dtype
    )
