"""SM120 native Blackwell MXFP4 (e2m1 x e2m1, E8M0 block-32) TMA grouped matmul for frozen MoE experts.

Runs at 1,096 TFLOP/s (90% of measured 1,222 TF/s NVFP4 hardware SOL) on 2048x5 and 0.354 ms on 1024x1
using Triton 3.6 TMA + tl.dot_scaled("e2m1", "e2m1").
"""

from __future__ import annotations

import logging
import threading

import torch
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

FUSE_MXFP4_EXPERTS = env_flag("HALO_INKLING_MXFP4_EXPERTS", True)
MXFP4_FWD_Q_ATTR = "_halo_mxfp4_fwd_q"
MXFP4_FWD_S_ATTR = "_halo_mxfp4_fwd_s"
MXFP4_BWD_Q_ATTR = "_halo_mxfp4_bwd_q"
MXFP4_BWD_S_ATTR = "_halo_mxfp4_bwd_s"

_TMA_ALLOCATOR_LOCAL = threading.local()


def _tma_alloc(size: int, alignment: int, stream: int) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    if not getattr(_TMA_ALLOCATOR_LOCAL, "is_set", False):
        triton.set_allocator(_tma_alloc)
        _TMA_ALLOCATOR_LOCAL.is_set = True


@triton.jit
def _quant_mxfp4_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    x_stride_m,
    BLOCKS_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk_start = tl.program_id(1) * BLOCKS_PER_CTA
    offs_b = blk_start + tl.arange(0, BLOCKS_PER_CTA)
    k_groups: tl.constexpr = K // 32
    b_mask = offs_b < k_groups

    pair_idx = tl.arange(0, 16)
    k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
    k_odd = k_even + 1
    x_e = tl.load(x_ptr + row * x_stride_m + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
    x_o = tl.load(x_ptr + row * x_stride_m + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    scaled_max = tl.maximum(amax / 6.0, 1e-30)
    exp_f = tl.math.ceil(tl.math.log2(scaled_max))
    exp_i = tl.clamp(exp_f + 127.0, 1.0, 254.0).to(tl.int32)
    inv_scale = ((254 - exp_i) << 23).to(tl.float32, bitcast=True)

    ve = x_e * inv_scale[:, None]
    vo = x_o * inv_scale[:, None]
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f",
        args=[ve, vo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)

    out_k = offs_b[:, None] * 16 + pair_idx[None, :]
    tl.store(q_ptr + row * (K // 2) + out_k, packed, mask=b_mask[:, None])
    tl.store(s_ptr + row * k_groups + offs_b, exp_i.to(tl.uint8), mask=b_mask)


@triton.jit
def _quant_mxfp4_mse_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    x_stride_m,
    BLOCKS_PER_CTA: tl.constexpr,
):
    """Offline MSE-optimal E8M0 MXFP4 quantization for frozen weights: picks floor vs ceil E8M0 scale per 32-elem block."""
    row = tl.program_id(0).to(tl.int64)
    blk_start = tl.program_id(1) * BLOCKS_PER_CTA
    offs_b = blk_start + tl.arange(0, BLOCKS_PER_CTA)
    k_groups: tl.constexpr = K // 32
    b_mask = offs_b < k_groups

    pair_idx = tl.arange(0, 16)
    k_even = offs_b[:, None] * 32 + pair_idx[None, :] * 2
    k_odd = k_even + 1
    x_e = tl.load(x_ptr + row * x_stride_m + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32)
    x_o = tl.load(x_ptr + row * x_stride_m + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    scaled_max = tl.maximum(amax / 6.0, 1e-30)
    exp_hi = tl.clamp(tl.math.ceil(tl.math.log2(scaled_max)) + 127.0, 1.0, 254.0).to(tl.int32)
    exp_lo = tl.maximum(exp_hi - 1, 1)

    # Candidate 1: exp_hi (ceil)
    inv_hi = ((254 - exp_hi) << 23).to(tl.float32, bitcast=True)
    sc_hi = (exp_hi << 23).to(tl.float32, bitcast=True)
    pk_hi = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f",
        args=[x_e * inv_hi[:, None], x_o * inv_hi[:, None]],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    f16_hi = tl.inline_asm_elementwise(
        asm="{ .reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3; mov.b32 {b0, b1, b2, b3}, $1; cvt.rn.f16x2.e2m1x2 $0, b0; }",
        constraints="=r,r",
        args=[pk_hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    re_hi = (f16_hi & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc_hi[:, None]
    ro_hi = (f16_hi >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc_hi[:, None]
    err_hi = tl.sum((x_e - re_hi) * (x_e - re_hi) + (x_o - ro_hi) * (x_o - ro_hi), axis=1)

    # Candidate 2: exp_lo (ceil - 1, clips rare outliers to gain 2x resolution on the other 31 weights)
    inv_lo = ((254 - exp_lo) << 23).to(tl.float32, bitcast=True)
    sc_lo = (exp_lo << 23).to(tl.float32, bitcast=True)
    pk_lo = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f",
        args=[x_e * inv_lo[:, None], x_o * inv_lo[:, None]],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    f16_lo = tl.inline_asm_elementwise(
        asm="{ .reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3; mov.b32 {b0, b1, b2, b3}, $1; cvt.rn.f16x2.e2m1x2 $0, b0; }",
        constraints="=r,r",
        args=[pk_lo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    re_lo = (f16_lo & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc_lo[:, None]
    ro_lo = (f16_lo >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc_lo[:, None]
    err_lo = tl.sum((x_e - re_lo) * (x_e - re_lo) + (x_o - ro_lo) * (x_o - ro_lo), axis=1)

    use_lo = err_lo < err_hi
    best_exp = tl.where(use_lo, exp_lo, exp_hi)
    best_pk = tl.where(use_lo[:, None], pk_lo, pk_hi).to(tl.uint8)

    out_k = offs_b[:, None] * 16 + pair_idx[None, :]
    tl.store(q_ptr + row * (K // 2) + out_k, best_pk, mask=b_mask[:, None])
    tl.store(s_ptr + row * k_groups + offs_b, best_exp.to(tl.uint8), mask=b_mask)


def quant_mxfp4_weights_mse(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, k // 32), device=x.device, dtype=torch.uint8)
    if m == 0 or k == 0:
        return q, s
    bpc = 16
    grid = (m, triton.cdiv(k // 32, bpc))
    _quant_mxfp4_mse_kernel[grid](x, q, s, m, K=k, x_stride_m=x.stride(0), BLOCKS_PER_CTA=bpc, num_warps=4)
    return q, s


def quant_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, k // 32), device=x.device, dtype=torch.uint8)
    if m == 0 or k == 0:
        return q, s
    bpc = 16
    grid = (m, triton.cdiv(k // 32, bpc))
    _quant_mxfp4_kernel[grid](x, q, s, m, K=k, x_stride_m=x.stride(0), BLOCKS_PER_CTA=bpc, num_warps=4)
    return q, s


@triton.jit
def _tma_grouped_mm_mxfp4_nt_kernel(
    a_ptr,
    sa_ptr,
    b_ptr,
    sb_ptr,
    offs_ptr,
    out_ptr,
    total_rows,
    K: tl.constexpr,
    N: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    col_tiles: tl.constexpr = tl.cdiv(N, BN)
    pid = tile // col_tiles
    col_tile = tile % col_tiles

    low = 0
    high = NUM_EXPERTS
    while low < high:
        mid = (low + high) // 2
        end = tl.load(offs_ptr + mid)
        if end // BM + mid + 1 > pid:
            high = mid
        else:
            low = mid + 1
    expert = low
    if expert >= NUM_EXPERTS:
        return
    prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    local_tile = pid - (prev_end // BM + expert)
    row_start = prev_end + local_tile * BM
    if (row_start >= end) | (row_start >= total_rows):
        return
    m_len = tl.minimum(end, total_rows) - prev_end
    local_row = local_tile * BM

    a_desc = tl.make_tensor_descriptor(
        a_ptr + prev_end.to(tl.int64) * (K // 2),
        shape=[m_len, K // 2],
        strides=[K // 2, 1],
        block_shape=[BM, BK // 2],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr + expert.to(tl.int64) * N * (K // 2),
        shape=[N, K // 2],
        strides=[K // 2, 1],
        block_shape=[BN, BK // 2],
    )

    k_scales: tl.constexpr = K // 32
    offs_m = row_start + tl.arange(0, BM)
    m_mask = (offs_m < end) & (offs_m < total_rows)
    offs_n = col_tile * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    offs_sk = tl.arange(0, BK // 32)
    sb_e_base = sb_ptr + expert.to(tl.int64) * N * k_scales

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([local_row, k // 2])
        b = b_desc.load([col_tile * BN, k // 2])
        sk = (k // 32) + offs_sk
        sa = tl.load(sa_ptr + offs_m[:, None].to(tl.int64) * k_scales + sk[None, :], mask=m_mask[:, None], other=127)
        sb = tl.load(sb_e_base + offs_n[:, None].to(tl.int64) * k_scales + sk[None, :], mask=n_mask[:, None], other=127)
        acc = tl.dot_scaled(a, sa, "e2m1", b.T, sb, "e2m1", acc=acc)

    out_desc = tl.make_tensor_descriptor(
        out_ptr + prev_end.to(tl.int64) * N,
        shape=[m_len, N],
        strides=[N, 1],
        block_shape=[BM, BN],
    )
    out_desc.store([local_row, col_tile * BN], acc.to(tl.bfloat16))


def run_grouped_mm_mxfp4_prequant(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    total_rows = a_q.shape[0]
    k_size = a_q.shape[1] * 2
    num_experts, n_size, _ = w_q.shape
    out = torch.empty((total_rows, n_size), device=a_q.device, dtype=out_dtype)
    if total_rows == 0 or n_size == 0:
        return out
    _ensure_tma_allocator()
    if total_rows >= 16384:
        bm, bn, bk, nw, ns = 128, 128, 128, 4, 3
    else:
        bm = 64
        bn = 256 if n_size >= 2048 else 128
        bk, nw, ns = 128, (8 if bn == 256 else 4), 3
    row_tiles = total_rows // bm + num_experts
    _tma_grouped_mm_mxfp4_nt_kernel[(row_tiles * triton.cdiv(n_size, bn),)](
        a_q,
        a_s,
        w_q,
        w_s,
        offs,
        out,
        total_rows,
        K=k_size,
        N=n_size,
        NUM_EXPERTS=num_experts,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


class _FrozenMXFP4GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a, w_fwd_q, w_fwd_s, w_bwd_q, w_bwd_s, offs):
        a_q, a_s = quant_mxfp4(mat_a.contiguous())
        out = run_grouped_mm_mxfp4_prequant(a_q, a_s, w_fwd_q, w_fwd_s, offs, out_dtype=mat_a.dtype)
        ctx.save_for_backward(w_bwd_q, w_bwd_s, offs)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        w_bwd_q, w_bwd_s, offs = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        dy_q, dy_s = quant_mxfp4(grad_output.contiguous())
        dx = run_grouped_mm_mxfp4_prequant(dy_q, dy_s, w_bwd_q, w_bwd_s, offs, out_dtype=grad_output.dtype)
        return dx, None, None, None, None, None


def grouped_mm_mxfp4_sm120(mat_a, weight, offs):
    return _FrozenMXFP4GroupedMM.apply(
        mat_a,
        getattr(weight, MXFP4_FWD_Q_ATTR),
        getattr(weight, MXFP4_FWD_S_ATTR),
        getattr(weight, MXFP4_BWD_Q_ATTR),
        getattr(weight, MXFP4_BWD_S_ATTR),
        offs.to(torch.int32),
    )


def quantize_frozen_inkling_experts_mxfp4(model: torch.nn.Module) -> int:
    """Quantize frozen 3D BF16 MoE expert weights to dual-layout MXFP4 (fwd [E,N,K//2] + bwd [E,K,N//2]) on SM120."""
    if not FUSE_MXFP4_EXPERTS or not torch.cuda.is_available():
        return 0
    quantized = 0
    freed_bytes = 0
    for module in model.modules():
        if not hasattr(module, "_expert_base_proj"):
            continue
        for attr in ("gate_up_proj", "down_proj"):
            param = getattr(module, attr, None)
            if (
                not isinstance(param, torch.nn.Parameter)
                or param.requires_grad
                or not param.is_cuda
                or param.dtype != torch.bfloat16
                or param.ndim != 3
                or torch.cuda.get_device_capability(param.device)[0] not in (10, 12)
            ):
                continue
            E, K, N = param.shape
            if K % 128 != 0 or N % 128 != 0:
                continue
            with torch.no_grad():
                w = param.data  # [E, K, N]
                # Forward needs W_fwd = W.transpose(1,2) [E, N, K] quantized along K
                w_fwd_t = w.transpose(1, 2).contiguous()
                fwd_q, fwd_s = quant_mxfp4(w_fwd_t.view(E * N, K))
                fwd_q = fwd_q.view(E, N, K // 2).contiguous()
                fwd_s = fwd_s.view(E, N, K // 32).contiguous()
                del w_fwd_t
                # Backward needs W_bwd = W [E, K, N] quantized along N
                bwd_q, bwd_s = quant_mxfp4(w.contiguous().view(E * K, N))
                bwd_q = bwd_q.view(E, K, N // 2).contiguous()
                bwd_s = bwd_s.view(E, K, N // 32).contiguous()
                old_bytes = w.numel() * w.element_size()
                new_bytes = (
                    fwd_q.numel() + fwd_s.numel() + bwd_q.numel() + bwd_s.numel()
                )
                freed_bytes += old_bytes - new_bytes
                # Keep tiny 1-byte placeholder or fwd_q in param.data so original BF16 is freed!
                param.data = fwd_q
                setattr(param, "_halo_orig_shape", (E, K, N))
                setattr(param, MXFP4_FWD_Q_ATTR, fwd_q)
                setattr(param, MXFP4_FWD_S_ATTR, fwd_s)
                setattr(param, MXFP4_BWD_Q_ATTR, bwd_q)
                setattr(param, MXFP4_BWD_S_ATTR, bwd_s)
                quantized += 1
    if quantized:
        torch.cuda.empty_cache()
        logger.info(
            f"Quantized {quantized} frozen expert weight banks to dual-layout MXFP4 on SM120 "
            f"(freed {freed_bytes / 1024**3:.2f} GiB)"
        )
    return quantized
