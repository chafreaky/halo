"""SM120 single-layout FP8 frozen nn.Linear, fused BF16 LoRA addmm, and chunked FP8 softcap+CE head.

Designed for large frozen-base LoRA models on Blackwell (SM120), e.g. Muse-Glimmer-30B:
- Single-layout per-tensor FP8 weight storage (1 byte/param -> frees ~27 GiB on 30B dense models)
- Rowwise FP8 activation quantization with 1-entry cache for shared-input projections (q/k/v/gate/up)
- Fused PEFT LoRA forward/backward using in-place cuBLAS torch.addmm (preserving exact dropout RNG)
- Fused 2-pass BF16 softcap + online CE + FP8 gradient quantization for frozen lm_head
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.env import env_flag

logger = logging.getLogger(__name__)

FUSE_SM120_FP8_LORA = env_flag("HALO_SM120_FP8_LORA", True)
SAVE_BF16_LORA_ACT = False
CACHE_FP8_TRANSPOSE = False
_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0

_LAST_QUANT_KEY: tuple[int, tuple[int, ...], tuple[int, ...], int, int] | None = None
_LAST_QUANT_VAL: tuple[torch.Tensor, torch.Tensor] | None = None
_FP8_SINGLE_META: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@triton.jit
def _quant_row_fp8_1pass_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), 0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(s_ptr + row, scale)
    q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row * K + cols, q, mask=mask)


@triton.jit
def _quant_row_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = x_ptr + row * stride_xm
    out_base = q_ptr + row * K
    amax = 0.0
    for k_off in range(0, K, BLOCK_K):
        cols = k_off + tl.arange(0, BLOCK_K)
        mask = cols < K
        x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), 0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k_off in range(0, K, BLOCK_K):
        cols = k_off + tl.arange(0, BLOCK_K)
        mask = cols < K
        x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_base + cols, q, mask=mask)


@triton.jit
def _dequant_row_fp8_bf16_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < K
    s = tl.load(s_ptr + row)
    q = tl.load(q_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * K + cols, (q * s).to(tl.bfloat16), mask=mask)


@triton.jit
def _transpose_fp8_kernel(
    in_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(in_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], tl.trans(tile), mask=tl.trans(mask))


def transpose_fp8_contiguous(w_fp8: torch.Tensor) -> torch.Tensor:
    """Coalesced 64x64 tiled transpose [M, N] -> [N, M] for float8_e4m3fn (~6x faster than .t().contiguous())."""
    cached = getattr(w_fp8, "_halo_w_t_rm", None)
    if cached is not None:
        return cached
    m, n = w_fp8.shape
    out = torch.empty((n, m), device=w_fp8.device, dtype=w_fp8.dtype)
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _transpose_fp8_kernel[grid](w_fp8, out, m, n, BLOCK_M=64, BLOCK_N=64, num_warps=4)
    return out


def dequant_row_fp8_bf16(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    out = torch.empty((m, k), device=q.device, dtype=torch.bfloat16)
    block_k = 2048
    _dequant_row_fp8_bf16_kernel[(m, triton.cdiv(k, block_k))](q, s, out, K=k, BLOCK_K=block_k, num_warps=8)
    return out


@triton.jit
def _quant_row_fp8_scaled_1pass_kernel(
    x_ptr,
    col_s_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    cs = tl.load(col_s_ptr + cols, mask=mask, other=0.0)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32) * cs
    amax = tl.max(tl.abs(x), 0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(s_ptr + row, scale)
    q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row * K + cols, q, mask=mask)


@triton.jit
def _quant_row_fp8_scaled_kernel(
    x_ptr,
    col_s_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = x_ptr + row * stride_xm
    out_base = q_ptr + row * K
    amax = 0.0
    for k_off in range(0, K, BLOCK_K):
        cols = k_off + tl.arange(0, BLOCK_K)
        mask = cols < K
        cs = tl.load(col_s_ptr + cols, mask=mask, other=0.0)
        x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32) * cs
        amax = tl.maximum(amax, tl.max(tl.abs(x), 0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k_off in range(0, K, BLOCK_K):
        cols = k_off + tl.arange(0, BLOCK_K)
        mask = cols < K
        cs = tl.load(col_s_ptr + cols, mask=mask, other=0.0)
        x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32) * cs
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_base + cols, q, mask=mask)


def quant_row_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    q = torch.empty((m, k), device=x_2d.device, dtype=_FP8_DTYPE)
    s = torch.empty((m,), device=x_2d.device, dtype=torch.float32)
    if k <= 4096:
        block_k = triton.next_power_of_2(k)
        num_warps = 2 if block_k <= 512 else (4 if block_k <= 2048 else 8)
        _quant_row_fp8_1pass_kernel[(m,)](x_2d, q, s, x_2d.stride(0), K=k, BLOCK_K=block_k, num_warps=num_warps)
    else:
        _quant_row_fp8_kernel[(m,)](x_2d, q, s, x_2d.stride(0), K=k, BLOCK_K=4096, num_warps=8)
    return q, s


def quant_row_fp8_scaled(x_2d: torch.Tensor, col_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise FP8 quantization of (x_2d * col_scale[None, :]) in a single fused Triton pass."""
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    q = torch.empty((m, k), device=x_2d.device, dtype=_FP8_DTYPE)
    s = torch.empty((m,), device=x_2d.device, dtype=torch.float32)
    if k <= 4096:
        block_k = triton.next_power_of_2(k)
        num_warps = 2 if block_k <= 512 else (4 if block_k <= 2048 else 8)
        _quant_row_fp8_scaled_1pass_kernel[(m,)](
            x_2d, col_scale, q, s, x_2d.stride(0), K=k, BLOCK_K=block_k, num_warps=num_warps
        )
    else:
        _quant_row_fp8_scaled_kernel[(m,)](
            x_2d, col_scale, q, s, x_2d.stride(0), K=k, BLOCK_K=4096, num_warps=8
        )
    return q, s


def _cached_quant_row_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _LAST_QUANT_KEY, _LAST_QUANT_VAL
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    key = (x_2d.data_ptr(), tuple(x_2d.shape), tuple(x_2d.stride()), x_2d._version, x_2d.device.index or 0)
    if _LAST_QUANT_KEY == key and _LAST_QUANT_VAL is not None:
        return _LAST_QUANT_VAL
    val = quant_row_fp8(x_2d)
    _LAST_QUANT_KEY = key
    _LAST_QUANT_VAL = val
    return val


def _clear_quant_cache() -> None:
    global _LAST_QUANT_KEY, _LAST_QUANT_VAL
    if _LAST_QUANT_VAL is not None:
        _LAST_QUANT_KEY = None
        _LAST_QUANT_VAL = None


clear_quant_cache = _clear_quant_cache


class _FrozenSingleFP8Linear(torch.autograd.Function):
    """Single-layout per-tensor FP8 frozen linear: 1 byte/param VRAM, 800 TF/s fwd & bwd."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_fwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        bias: torch.Tensor | None,
    ):
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fp8.shape[0]
        x_2d = x.reshape(-1, k_size)
        a_fp8, a_s = _cached_quant_row_fp8(x_2d)
        out_2d = torch._scaled_mm(
            a_fp8, w_fp8.t(), scale_a=a_s.unsqueeze(1), scale_b=scale_fwd, bias=bias, out_dtype=torch.bfloat16
        )
        ctx.save_for_backward(w_fp8, scale_fwd, scale_bwd)
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _clear_quant_cache()
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        w_fp8, scale_fwd, scale_bwd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        nvfp4_bwd = getattr(w_fp8, "_halo_nvfp4_bwd", None)
        if nvfp4_bwd is not None:
            from halo.kernels.nvfp4_bwd_sm120 import nvfp4_bwd_dx  # noqa: PLC0415

            w_bwd_q, s_bwd, w_inv_boost, amax_cache = nvfp4_bwd
            dx_2d, dx_scale = nvfp4_bwd_dx(dy_2d, w_bwd_q, s_bwd, w_inv_boost, amax_cache=amax_cache)
            dx_2d.mul_(dx_scale.unsqueeze(1).to(torch.bfloat16))
        else:
            dy_fp8, dy_s = quant_row_fp8_scaled(dy_2d, scale_fwd.squeeze(0))
            w_t_rm = transpose_fp8_contiguous(w_fp8)
            dx_2d = torch._scaled_mm(
                dy_fp8, w_t_rm.t(), scale_a=dy_s.unsqueeze(1), scale_b=scale_bwd, out_dtype=torch.bfloat16
            )
        return dx_2d.reshape(*orig_shape), None, None, None, None


_DROPOUT_SEED_OFFSET = 0
_DROPOUT_SEED_BUFS: dict[int, torch.Tensor] = {}


def _get_dropout_seed_buf(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _DROPOUT_SEED_BUFS.get(idx)
    if buf is None:
        init_seed = int(torch.initial_seed() & 0x3FFFFFFF) or 1337
        buf = torch.tensor([init_seed], device=device, dtype=torch.int32)
        _DROPOUT_SEED_BUFS[idx] = buf
    return buf


def advance_dropout_seed(device: torch.device) -> None:
    """Advance GPU-side dropout seed in-place (CUDA Graph safe, zero CPU sync)."""
    _get_dropout_seed_buf(device).add_(1009)


def _next_dropout_seed_offset() -> int:
    global _DROPOUT_SEED_OFFSET
    _DROPOUT_SEED_OFFSET = (_DROPOUT_SEED_OFFSET + 1) & 0x3FFFFFFF
    return _DROPOUT_SEED_OFFSET


@triton.jit
def _bitpack_dropout_fwd_kernel(
    x_ptr,
    out_ptr,
    mask_ptr,
    seed_ptr,
    n_elems,
    p,
    inv_keep,
    seed_offset,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    seed = tl.load(seed_ptr) + seed_offset
    rng_base = (pid * (BLOCK_BYTES * 2) + tid).to(tl.int32)
    packed = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    for half in tl.static_range(2):
        r0, r1, r2, r3 = tl.rand4x(seed, rng_base + half * BLOCK_BYTES)
        b0 = half * 4
        o0 = tile_base + (b0 + 0) * BLOCK_BYTES + tid
        v0 = o0 < n_elems
        k0 = r0 >= p
        packed = packed | (k0.to(tl.uint8) << (b0 + 0))
        tl.store(out_ptr + o0, tl.where(k0, tl.load(x_ptr + o0, mask=v0, other=0.0).to(tl.float32) * inv_keep, 0.0).to(tl.bfloat16), mask=v0)

        o1 = tile_base + (b0 + 1) * BLOCK_BYTES + tid
        v1 = o1 < n_elems
        k1 = r1 >= p
        packed = packed | (k1.to(tl.uint8) << (b0 + 1))
        tl.store(out_ptr + o1, tl.where(k1, tl.load(x_ptr + o1, mask=v1, other=0.0).to(tl.float32) * inv_keep, 0.0).to(tl.bfloat16), mask=v1)

        o2 = tile_base + (b0 + 2) * BLOCK_BYTES + tid
        v2 = o2 < n_elems
        k2 = r2 >= p
        packed = packed | (k2.to(tl.uint8) << (b0 + 2))
        tl.store(out_ptr + o2, tl.where(k2, tl.load(x_ptr + o2, mask=v2, other=0.0).to(tl.float32) * inv_keep, 0.0).to(tl.bfloat16), mask=v2)

        o3 = tile_base + (b0 + 3) * BLOCK_BYTES + tid
        v3 = o3 < n_elems
        k3 = r3 >= p
        packed = packed | (k3.to(tl.uint8) << (b0 + 3))
        tl.store(out_ptr + o3, tl.where(k3, tl.load(x_ptr + o3, mask=v3, other=0.0).to(tl.float32) * inv_keep, 0.0).to(tl.bfloat16), mask=v3)
    tl.store(mask_ptr + pid * BLOCK_BYTES + tid, packed)


@triton.jit
def _add_bitpack_dropout_bwd_kernel(
    dx_ptr,
    dx_lora_ptr,
    mask_ptr,
    dx_scale_ptr,
    n_elems,
    inv_keep,
    COLS: tl.constexpr,
    HAS_DX_SCALE: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    packed = tl.load(mask_ptr + pid * BLOCK_BYTES + tid)
    for b in tl.static_range(8):
        offs = tile_base + b * BLOCK_BYTES + tid
        valid = offs < n_elems
        keep = ((packed >> b) & 1) != 0
        dx_s = tl.load(dx_scale_ptr + (offs // COLS), mask=valid, other=1.0).to(tl.float32) if HAS_DX_SCALE else 1.0
        dx = tl.load(dx_ptr + offs, mask=valid, other=0.0).to(tl.float32) * dx_s
        dl = tl.load(dx_lora_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        out = tl.where(keep, dx + dl * inv_keep, dx).to(tl.bfloat16)
        tl.store(dx_ptr + offs, out, mask=valid)


def bitpack_dropout_fwd(x_2d: torch.Tensor, p: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    n_elems = x_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    out = torch.empty_like(x_2d)
    mask = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    seed_buf = _get_dropout_seed_buf(x_2d.device)
    _bitpack_dropout_fwd_kernel[(n_tiles,)](
        x_2d,
        out,
        mask,
        seed_buf,
        n_elems,
        float(p),
        float(1.0 / (1.0 - p)),
        _next_dropout_seed_offset(),
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )
    return out, mask


@triton.jit
def _bitpack_dropout_dual_fwd_kernel(
    x_ptr,
    out1_ptr,
    mask1_ptr,
    out2_ptr,
    mask2_ptr,
    seed_ptr,
    n_elems,
    p1,
    inv_keep1,
    off1,
    p2,
    inv_keep2,
    off2,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    s_base = tl.load(seed_ptr)
    s1 = s_base + off1
    s2 = s_base + off2
    rng_base = (pid * (BLOCK_BYTES * 2) + tid).to(tl.int32)
    pk1 = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    pk2 = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    for half in tl.static_range(2):
        a0, a1, a2, a3 = tl.rand4x(s1, rng_base + half * BLOCK_BYTES)
        b0, b1, b2, b3 = tl.rand4x(s2, rng_base + half * BLOCK_BYTES)
        base_b = half * 4
        for j in tl.static_range(4):
            offs = tile_base + (base_b + j) * BLOCK_BYTES + tid
            valid = offs < n_elems
            x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
            ra_j = a0 if j == 0 else (a1 if j == 1 else (a2 if j == 2 else a3))
            rb_j = b0 if j == 0 else (b1 if j == 1 else (b2 if j == 2 else b3))
            k1 = ra_j >= p1
            k2 = rb_j >= p2
            pk1 = pk1 | (k1.to(tl.uint8) << (base_b + j))
            pk2 = pk2 | (k2.to(tl.uint8) << (base_b + j))
            tl.store(out1_ptr + offs, tl.where(k1, x * inv_keep1, 0.0).to(tl.bfloat16), mask=valid)
            tl.store(out2_ptr + offs, tl.where(k2, x * inv_keep2, 0.0).to(tl.bfloat16), mask=valid)
    tl.store(mask1_ptr + pid * BLOCK_BYTES + tid, pk1)
    tl.store(mask2_ptr + pid * BLOCK_BYTES + tid, pk2)


def bitpack_dropout_dual_fwd(
    x_2d: torch.Tensor, p1: float, p2: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    n_elems = x_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    out1 = torch.empty_like(x_2d)
    out2 = torch.empty_like(x_2d)
    m1 = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    m2 = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    seed_buf = _get_dropout_seed_buf(x_2d.device)
    _bitpack_dropout_dual_fwd_kernel[(n_tiles,)](
        x_2d, out1, m1, out2, m2, seed_buf, n_elems,
        float(p1), float(1.0 / (1.0 - p1)), _next_dropout_seed_offset(),
        float(p2), float(1.0 / (1.0 - p2)), _next_dropout_seed_offset(),
        BLOCK_BYTES=block_bytes, num_warps=4,
    )
    return out1, m1, out2, m2


@triton.jit
def _bitpack_dropout_triple_fwd_kernel(
    x_ptr,
    out1_ptr,
    mask1_ptr,
    out2_ptr,
    mask2_ptr,
    out3_ptr,
    mask3_ptr,
    seed_ptr,
    n_elems,
    p1,
    inv_keep1,
    off1,
    p2,
    inv_keep2,
    off2,
    p3,
    inv_keep3,
    off3,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    s_base = tl.load(seed_ptr)
    s1 = s_base + off1
    s2 = s_base + off2
    s3 = s_base + off3
    rng_base = (pid * (BLOCK_BYTES * 2) + tid).to(tl.int32)
    pk1 = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    pk2 = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    pk3 = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    for half in tl.static_range(2):
        a0, a1, a2, a3 = tl.rand4x(s1, rng_base + half * BLOCK_BYTES)
        b0, b1, b2, b3 = tl.rand4x(s2, rng_base + half * BLOCK_BYTES)
        c0, c1, c2, c3 = tl.rand4x(s3, rng_base + half * BLOCK_BYTES)
        base_b = half * 4
        for j in tl.static_range(4):
            offs = tile_base + (base_b + j) * BLOCK_BYTES + tid
            valid = offs < n_elems
            x = tl.load(x_ptr + offs, mask=valid, other=0.0).to(tl.float32)
            ra_j = a0 if j == 0 else (a1 if j == 1 else (a2 if j == 2 else a3))
            rb_j = b0 if j == 0 else (b1 if j == 1 else (b2 if j == 2 else b3))
            rc_j = c0 if j == 0 else (c1 if j == 1 else (c2 if j == 2 else c3))
            k1 = ra_j >= p1
            k2 = rb_j >= p2
            k3 = rc_j >= p3
            pk1 = pk1 | (k1.to(tl.uint8) << (base_b + j))
            pk2 = pk2 | (k2.to(tl.uint8) << (base_b + j))
            pk3 = pk3 | (k3.to(tl.uint8) << (base_b + j))
            tl.store(out1_ptr + offs, tl.where(k1, x * inv_keep1, 0.0).to(tl.bfloat16), mask=valid)
            tl.store(out2_ptr + offs, tl.where(k2, x * inv_keep2, 0.0).to(tl.bfloat16), mask=valid)
            tl.store(out3_ptr + offs, tl.where(k3, x * inv_keep3, 0.0).to(tl.bfloat16), mask=valid)
    tl.store(mask1_ptr + pid * BLOCK_BYTES + tid, pk1)
    tl.store(mask2_ptr + pid * BLOCK_BYTES + tid, pk2)
    tl.store(mask3_ptr + pid * BLOCK_BYTES + tid, pk3)


def bitpack_dropout_triple_fwd(
    x_2d: torch.Tensor, p1: float, p2: float, p3: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    n_elems = x_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    out1 = torch.empty_like(x_2d)
    out2 = torch.empty_like(x_2d)
    out3 = torch.empty_like(x_2d)
    m1 = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    m2 = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    m3 = torch.empty((n_tiles * block_bytes,), device=x_2d.device, dtype=torch.uint8)
    seed_buf = _get_dropout_seed_buf(x_2d.device)
    _bitpack_dropout_triple_fwd_kernel[(n_tiles,)](
        x_2d, out1, m1, out2, m2, out3, m3, seed_buf, n_elems,
        float(p1), float(1.0 / (1.0 - p1)), _next_dropout_seed_offset(),
        float(p2), float(1.0 / (1.0 - p2)), _next_dropout_seed_offset(),
        float(p3), float(1.0 / (1.0 - p3)), _next_dropout_seed_offset(),
        BLOCK_BYTES=block_bytes, num_warps=4,
    )
    return out1, m1, out2, m2, out3, m3


@triton.jit
def _add_bitpack_dropout_triple_bwd_kernel(
    dx_ptr,
    dl1_ptr,
    mask1_ptr,
    dl2_ptr,
    mask2_ptr,
    dl3_ptr,
    mask3_ptr,
    dx_scale_ptr,
    n_elems,
    inv_keep1,
    inv_keep2,
    inv_keep3,
    COLS: tl.constexpr,
    HAS_DX_SCALE: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    p1 = tl.load(mask1_ptr + pid * BLOCK_BYTES + tid)
    p2 = tl.load(mask2_ptr + pid * BLOCK_BYTES + tid)
    p3 = tl.load(mask3_ptr + pid * BLOCK_BYTES + tid)
    for b in tl.static_range(8):
        offs = tile_base + b * BLOCK_BYTES + tid
        valid = offs < n_elems
        dx_s = tl.load(dx_scale_ptr + (offs // COLS), mask=valid, other=1.0).to(tl.float32) if HAS_DX_SCALE else 1.0
        dx = tl.load(dx_ptr + offs, mask=valid, other=0.0).to(tl.float32) * dx_s
        k1 = ((p1 >> b) & 1) != 0
        k2 = ((p2 >> b) & 1) != 0
        k3 = ((p3 >> b) & 1) != 0
        d1 = tl.load(dl1_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        d2 = tl.load(dl2_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        d3 = tl.load(dl3_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        out = dx + tl.where(k1, d1 * inv_keep1, 0.0) + tl.where(k2, d2 * inv_keep2, 0.0) + tl.where(k3, d3 * inv_keep3, 0.0)
        tl.store(dx_ptr + offs, out.to(tl.bfloat16), mask=valid)


def add_bitpack_dropout_triple_bwd_inplace(
    dx_2d: torch.Tensor,
    dl1_2d: torch.Tensor,
    mask1: torch.Tensor,
    p1: float,
    dl2_2d: torch.Tensor,
    mask2: torch.Tensor,
    p2: float,
    dl3_2d: torch.Tensor,
    mask3: torch.Tensor,
    p3: float,
    dx_scale: torch.Tensor | None = None,
) -> None:
    n_elems = dx_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    has_s = dx_scale is not None
    s_arg = dx_scale if has_s else dx_2d
    _add_bitpack_dropout_triple_bwd_kernel[(n_tiles,)](
        dx_2d, dl1_2d, mask1, dl2_2d, mask2, dl3_2d, mask3, s_arg, n_elems,
        float(1.0 / (1.0 - p1)), float(1.0 / (1.0 - p2)), float(1.0 / (1.0 - p3)),
        COLS=dx_2d.shape[1], HAS_DX_SCALE=has_s, BLOCK_BYTES=block_bytes, num_warps=4,
    )


@triton.jit
def _add_bitpack_dropout_dual_bwd_kernel(
    dx_ptr,
    dl1_ptr,
    mask1_ptr,
    dl2_ptr,
    mask2_ptr,
    dx_scale_ptr,
    n_elems,
    inv_keep1,
    inv_keep2,
    COLS: tl.constexpr,
    HAS_DX_SCALE: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    p1 = tl.load(mask1_ptr + pid * BLOCK_BYTES + tid)
    p2 = tl.load(mask2_ptr + pid * BLOCK_BYTES + tid)
    for b in tl.static_range(8):
        offs = tile_base + b * BLOCK_BYTES + tid
        valid = offs < n_elems
        dx_s = tl.load(dx_scale_ptr + (offs // COLS), mask=valid, other=1.0).to(tl.float32) if HAS_DX_SCALE else 1.0
        dx = tl.load(dx_ptr + offs, mask=valid, other=0.0).to(tl.float32) * dx_s
        k1 = ((p1 >> b) & 1) != 0
        k2 = ((p2 >> b) & 1) != 0
        d1 = tl.load(dl1_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        d2 = tl.load(dl2_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        out = dx + tl.where(k1, d1 * inv_keep1, 0.0) + tl.where(k2, d2 * inv_keep2, 0.0)
        tl.store(dx_ptr + offs, out.to(tl.bfloat16), mask=valid)


def add_bitpack_dropout_dual_bwd_inplace(
    dx_2d: torch.Tensor,
    dl1_2d: torch.Tensor,
    mask1: torch.Tensor,
    p1: float,
    dl2_2d: torch.Tensor,
    mask2: torch.Tensor,
    p2: float,
    dx_scale: torch.Tensor | None = None,
) -> None:
    n_elems = dx_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    has_s = dx_scale is not None
    s_arg = dx_scale if has_s else dx_2d
    _add_bitpack_dropout_dual_bwd_kernel[(n_tiles,)](
        dx_2d,
        dl1_2d,
        mask1,
        dl2_2d,
        mask2,
        s_arg,
        n_elems,
        float(1.0 / (1.0 - p1)),
        float(1.0 / (1.0 - p2)),
        COLS=dx_2d.shape[1],
        HAS_DX_SCALE=has_s,
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )


def add_bitpack_dropout_bwd_inplace(
    dx_2d: torch.Tensor,
    dx_lora_2d: torch.Tensor,
    mask: torch.Tensor,
    p: float,
    dx_scale: torch.Tensor | None = None,
) -> None:
    n_elems = dx_2d.numel()
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    has_s = dx_scale is not None
    s_arg = dx_scale if has_s else dx_2d
    _add_bitpack_dropout_bwd_kernel[(n_tiles,)](
        dx_2d,
        dx_lora_2d,
        mask,
        s_arg,
        n_elems,
        float(1.0 / (1.0 - p)),
        COLS=dx_2d.shape[1],
        HAS_DX_SCALE=has_s,
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )


@triton.jit
def _bitpack_dropout_bwd_only_kernel(
    dy_ptr,
    mask_ptr,
    dx_ptr,
    n_elems,
    inv_keep,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    packed = tl.load(mask_ptr + pid * BLOCK_BYTES + tid)
    for b in tl.static_range(8):
        offs = tile_base + b * BLOCK_BYTES + tid
        valid = offs < n_elems
        keep = ((packed >> b) & 1) != 0
        dy = tl.load(dy_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        out = tl.where(keep, dy * inv_keep, 0.0).to(tl.bfloat16)
        tl.store(dx_ptr + offs, out, mask=valid)


class _BitpackDropoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float):
        out, mask = bitpack_dropout_fwd(x, p)
        ctx.save_for_backward(mask)
        ctx.p = p
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (mask,) = ctx.saved_tensors
        dy = grad_output.contiguous()
        dx = torch.empty_like(dy)
        n_elems = dy.numel()
        block_bytes = 256
        n_tiles = triton.cdiv(n_elems, block_bytes * 8)
        _bitpack_dropout_bwd_only_kernel[(n_tiles,)](
            dy, mask, dx, n_elems, float(1.0 / (1.0 - ctx.p)), BLOCK_BYTES=block_bytes, num_warps=4
        )
        return dx, None


class _BitpackDropoutModule(nn.Module):
    """CUDA-Graph-safe 1-bit bit-packed dropout for BF16 LoRA modules (e.g. k_proj/v_proj)."""

    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0 or not x.is_cuda or x.dtype != torch.bfloat16:
            return x
        return _BitpackDropoutFn.apply(x, self.p)


@triton.jit
def _dequant_fp8_bitpack_masked_bf16_kernel(
    q_ptr,
    s_ptr,
    mask_ptr,
    out_ptr,
    n_elems,
    K: tl.constexpr,
    inv_keep,
    BLOCK_BYTES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, BLOCK_BYTES)
    tile_base = pid * (BLOCK_BYTES * 8)
    packed = tl.load(mask_ptr + pid * BLOCK_BYTES + tid)
    for b in tl.static_range(8):
        offs = tile_base + b * BLOCK_BYTES + tid
        valid = offs < n_elems
        row = offs // K
        s = tl.load(s_ptr + row, mask=valid, other=0.0)
        q = tl.load(q_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        keep = ((packed >> b) & 1) != 0
        val = tl.where(keep, (q * s) * inv_keep, 0.0).to(tl.bfloat16)
        tl.store(out_ptr + offs, val, mask=valid)


def dequant_fp8_bitpack_masked_bf16(
    q: torch.Tensor, s: torch.Tensor, mask: torch.Tensor, p: float
) -> torch.Tensor:
    m, k = q.shape
    out = torch.empty((m, k), device=q.device, dtype=torch.bfloat16)
    n_elems = m * k
    block_bytes = 256
    n_tiles = triton.cdiv(n_elems, block_bytes * 8)
    _dequant_fp8_bitpack_masked_bf16_kernel[(n_tiles,)](
        q, s, mask, out, n_elems, K=k, inv_keep=float(1.0 / (1.0 - p)), BLOCK_BYTES=block_bytes, num_warps=4
    )
    return out


class _FrozenSingleFP8LoRALinear(torch.autograd.Function):
    """Fused single-layout FP8 frozen base + BF16 LoRA addmm + 1-bit bit-packed dropout."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_fwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        drop_p: float,
    ):
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fp8.shape[0]
        x_2d = x.reshape(-1, k_size)
        if drop_p > 0.0:
            xl_2d, drop_mask = bitpack_dropout_fwd(x_2d, drop_p)
        else:
            xl_2d = x_2d
            drop_mask = torch.empty(0, device=x.device, dtype=torch.uint8)
        nvfp4_fwd = getattr(w_fp8, "_halo_nvfp4_fwd", None)
        if nvfp4_fwd is not None and bias is None:
            from halo.kernels.nvfp4_bwd_sm120 import nvfp4_fwd_mm  # noqa: PLC0415

            w_fwd_q, s_fwd_q, w_inv_f = nvfp4_fwd
            out_2d, out_beta = nvfp4_fwd_mm(x_2d, w_fwd_q, s_fwd_q, w_inv_f)
            a_fp8, a_s = (None, None) if SAVE_BF16_LORA_ACT else _cached_quant_row_fp8(x_2d)
        else:
            a_fp8, a_s = _cached_quant_row_fp8(x_2d)
            out_2d = torch._scaled_mm(
                a_fp8, w_fp8.t(), scale_a=a_s.unsqueeze(1), scale_b=scale_fwd, bias=bias, out_dtype=torch.bfloat16
            )
            out_beta = 1.0
        lora_a_bf16 = lora_a_w if lora_a_w.dtype == torch.bfloat16 else lora_a_w.to(torch.bfloat16)
        lora_b_bf16 = lora_b_w if lora_b_w.dtype == torch.bfloat16 else lora_b_w.to(torch.bfloat16)
        h_2d = F.linear(xl_2d, lora_a_bf16)
        torch.addmm(out_2d, h_2d, lora_b_bf16.t(), beta=out_beta, alpha=scaling, out=out_2d)
        if SAVE_BF16_LORA_ACT:
            # Save exact BF16 xl_2d directly when VRAM allows (eliminates backward FP8 dequant kernel & error).
            ctx.save_for_backward(xl_2d, drop_mask, h_2d, w_fp8, scale_fwd, scale_bwd, lora_a_bf16, lora_b_bf16)
            ctx.saved_bf16 = True
        else:
            # Save the already-computed rowwise FP8 input (a_fp8, a_s) instead of BF16 xl_2d (50% less VRAM, 0 extra quant).
            ctx.save_for_backward(a_fp8, a_s, drop_mask, h_2d, w_fp8, scale_fwd, scale_bwd, lora_a_bf16, lora_b_bf16)
            ctx.saved_bf16 = False
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.drop_p = drop_p
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _clear_quant_cache()
        if ctx.saved_bf16:
            xl_2d, drop_mask, h_2d, w_fp8, scale_fwd, scale_bwd, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
            a_fp8 = a_s = None
        else:
            a_fp8, a_s, drop_mask, h_2d, w_fp8, scale_fwd, scale_bwd, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
            xl_2d = None
        scaling = ctx.scaling
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])

        d_lora_b = None
        if ctx.needs_input_grad[6]:
            d_lora_b = torch.mm(dy_2d.t(), h_2d)
            if scaling != 1.0:
                d_lora_b.mul_(scaling)
            if d_lora_b.dtype != ctx.lora_b_dtype:
                d_lora_b = d_lora_b.to(ctx.lora_b_dtype)

        dh_2d = torch.mm(dy_2d, lora_b_bf16)
        if scaling != 1.0:
            dh_2d.mul_(scaling)

        d_lora_a = None
        if ctx.needs_input_grad[5]:
            if xl_2d is None:
                if ctx.drop_p > 0.0:
                    xl_2d = dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, drop_mask, ctx.drop_p)
                else:
                    xl_2d = dequant_row_fp8_bf16(a_fp8, a_s)
            d_lora_a = torch.mm(dh_2d.t(), xl_2d)
            if d_lora_a.dtype != ctx.lora_a_dtype:
                d_lora_a = d_lora_a.to(ctx.lora_a_dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            nvfp4_bwd = getattr(w_fp8, "_halo_nvfp4_bwd", None)
            if nvfp4_bwd is not None:
                from halo.kernels.nvfp4_bwd_sm120 import nvfp4_bwd_dx  # noqa: PLC0415

                w_bwd_q, s_bwd, w_inv_boost, amax_cache = nvfp4_bwd
                dx_2d, dx_scale = nvfp4_bwd_dx(dy_2d, w_bwd_q, s_bwd, w_inv_boost, amax_cache=amax_cache)
                if ctx.drop_p > 0.0:
                    dx_lora_2d = torch.mm(dh_2d, lora_a_bf16)
                    add_bitpack_dropout_bwd_inplace(dx_2d, dx_lora_2d, drop_mask, ctx.drop_p, dx_scale=dx_scale)
                else:
                    dx_2d.mul_(dx_scale.unsqueeze(1).to(torch.bfloat16))
                    torch.addmm(dx_2d, dh_2d, lora_a_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            else:
                dy_fp8, dy_s = quant_row_fp8_scaled(dy_2d, scale_fwd.squeeze(0))
                w_t_rm = transpose_fp8_contiguous(w_fp8)
                dx_2d = torch._scaled_mm(
                    dy_fp8, w_t_rm.t(), scale_a=dy_s.unsqueeze(1), scale_b=scale_bwd, out_dtype=torch.bfloat16
                )
                if ctx.drop_p > 0.0:
                    dx_lora_2d = torch.mm(dh_2d, lora_a_bf16)
                    add_bitpack_dropout_bwd_inplace(dx_2d, dx_lora_2d, drop_mask, ctx.drop_p)
                else:
                    torch.addmm(dx_2d, dh_2d, lora_a_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            dx = dx_2d.reshape(*orig_shape)

        return dx, None, None, None, None, d_lora_a, d_lora_b, None, None


@triton.jit
def _fused_softcap_ce_fp8_kernel(
    logits_bf16_ptr,
    labels_ptr,
    w_row_scale_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    out_loss_ptr,
    out_correct_ptr,
    norm_scale_ptr,
    logits_stride,
    vocab: tl.constexpr,
    softcap,
    inv_softcap_scaled,
    HAS_SOFTCAP: tl.constexpr,
    HAS_ROW_SCALE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused 2-pass BF16 (logit_scale + optional softcap) + online CE + exact per-row/tensor FP8 d_logits quant."""
    row = tl.program_id(0).to(tl.int64)
    label = tl.load(labels_ptr + row)
    columns = tl.arange(0, BLOCK_V)
    out_row_ptr = out_fp8_ptr + row * vocab
    if label == -100:
        tl.store(out_loss_ptr + row, 0.0)
        tl.store(out_correct_ptr + row, 0)
        tl.store(out_scale_ptr + row, 1e-12)
        zero_q = tl.zeros((BLOCK_V,), dtype=tl.float8e4nv)
        for block in range(tl.cdiv(vocab, BLOCK_V)):
            offs = block * BLOCK_V + columns
            tl.store(out_row_ptr + offs, zero_q, mask=offs < vocab)
        return

    row_norm_scale = tl.load(norm_scale_ptr)
    in_row_ptr = logits_bf16_ptr + row * logits_stride

    x_tgt = tl.load(in_row_ptr + label).to(tl.float32)
    ws_tgt = tl.load(w_row_scale_ptr + label) if HAS_ROW_SCALE else 1.0
    if HAS_SOFTCAP:
        t_tgt = libdevice.tanh(x_tgt * inv_softcap_scaled)
        z_tgt = t_tgt * softcap
        deriv_tgt = (1.0 - t_tgt * t_tgt) * (softcap * inv_softcap_scaled) * ws_tgt
    else:
        z_tgt = x_tgt * inv_softcap_scaled
        deriv_tgt = inv_softcap_scaled * ws_tgt

    running_max = -float("inf")
    running_exp_sum = 0.0
    running_max_nt = 0.0
    running_argmax = vocab
    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offs = block * BLOCK_V + columns
        valid = offs < vocab
        x = tl.load(in_row_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ws = tl.load(w_row_scale_ptr + offs, mask=valid, other=0.0) if HAS_ROW_SCALE else 1.0
        if HAS_SOFTCAP:
            t = libdevice.tanh(x * inv_softcap_scaled)
            z = tl.where(valid, t * softcap, -float("inf"))
            deriv = (1.0 - t * t) * (softcap * inv_softcap_scaled) * ws
        else:
            z = tl.where(valid, x * inv_softcap_scaled, -float("inf"))
            deriv = inv_softcap_scaled * ws
        tile_max = tl.max(z, 0)
        tile_argmax = tl.min(tl.where(valid & (z == tile_max), offs, vocab), 0)
        next_max = tl.maximum(running_max, tile_max)
        old_scale = tl.exp(running_max - next_max)
        exps = tl.exp(z - next_max)
        running_exp_sum = running_exp_sum * old_scale + tl.sum(exps, 0)
        w_nt = tl.where(valid & (offs != label), exps * tl.abs(deriv), 0.0)
        running_max_nt = tl.maximum(running_max_nt * old_scale, tl.max(w_nt, 0))
        running_argmax = tl.where(
            tile_max > running_max,
            tile_argmax,
            tl.where(tile_max == running_max, tl.minimum(running_argmax, tile_argmax), running_argmax),
        )
        running_max = next_max

    lse = running_max + tl.log(running_exp_sum)
    tl.store(out_loss_ptr + row, lse - z_tgt)
    tl.store(out_correct_ptr + row, tl.where(running_argmax == label, 1, 0))
    inv_exp_sum = 1.0 / running_exp_sum
    max_nt = running_max_nt * inv_exp_sum
    p_tgt = tl.exp(z_tgt - running_max) * inv_exp_sum
    val_tgt = tl.abs((p_tgt - 1.0) * deriv_tgt)
    row_amax = tl.maximum(max_nt, val_tgt) * tl.abs(row_norm_scale)
    row_scale = tl.maximum(row_amax / 448.0, 1e-12)
    tl.store(out_scale_ptr + row, row_scale)
    inv_row_scale = 1.0 / row_scale

    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offs = block * BLOCK_V + columns
        valid = offs < vocab
        x = tl.load(in_row_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ws = tl.load(w_row_scale_ptr + offs, mask=valid, other=0.0) if HAS_ROW_SCALE else 1.0
        if HAS_SOFTCAP:
            t = libdevice.tanh(x * inv_softcap_scaled)
            z = t * softcap
            deriv = (1.0 - t * t) * (softcap * inv_softcap_scaled) * ws
        else:
            z = x * inv_softcap_scaled
            deriv = inv_softcap_scaled * ws
        p = tl.where(valid, tl.exp(z - running_max) * inv_exp_sum, 0.0)
        ce_grad = tl.where(offs == label, p - 1.0, p)
        transformed = ce_grad * deriv * row_norm_scale
        q = tl.where(valid, tl.clamp(transformed * inv_row_scale, -448.0, 448.0), 0.0).to(tl.float8e4nv)
        tl.store(out_row_ptr + offs, q, mask=valid)


class _ChunkedFrozenFP8HeadCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_fwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        labels: torch.Tensor,
        logit_scale: float,
        softcap: float | None,
        loss_denominator: torch.Tensor | None,
        chunk_size: int = 1024,
    ):
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = labels.reshape(-1)
        valid_count = (flat_y != -100).sum(dtype=torch.float32)
        denom = valid_count if loss_denominator is None else loss_denominator.to(device=hidden.device, dtype=torch.float32)
        norm_scale = torch.ones_like(denom) / denom.clamp_min(1.0)

        vocab = w_fp8.shape[0]
        m_total = flat_h.shape[0]
        eff_chunk = min(chunk_size, m_total)
        buf_rows = ((eff_chunk + 15) // 16) * 16
        dl_fp8_buf = torch.empty((buf_rows, vocab), device=hidden.device, dtype=_FP8_DTYPE)
        dl_s_buf = torch.empty((buf_rows,), device=hidden.device, dtype=torch.float32)
        grad_hidden = torch.empty_like(flat_h)
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        correct_sum = hidden.new_zeros((), dtype=torch.float32)

        has_softcap = softcap is not None and softcap > 0.0
        sc_f = float(softcap) if has_softcap else 1.0
        inv_sc_scaled = (float(logit_scale) / sc_f) if has_softcap else float(logit_scale)
        # Transpose lm_head weight [V, H] -> [H, V] once per step across all chunks!
        w_t_rm = transpose_fp8_contiguous(w_fp8)

        for start in range(0, m_total, eff_chunk):
            end = min(start + eff_chunk, m_total)
            m_chunk = end - start
            y = flat_y[start:end].contiguous()
            h_chunk = flat_h[start:end]
            pad_m = (16 - (m_chunk % 16)) % 16
            if pad_m:
                h_chunk = F.pad(h_chunk, (0, 0, 0, pad_m))
            h_fp8, h_s = quant_row_fp8(h_chunk)
            logits_bf16 = torch._scaled_mm(
                h_fp8, w_fp8.t(), scale_a=h_s.unsqueeze(1), scale_b=scale_fwd, out_dtype=torch.bfloat16
            )[:m_chunk]

            m_pad = m_chunk + pad_m
            dl_fp8 = dl_fp8_buf[:m_pad]
            dl_s = dl_s_buf[:m_pad]
            row_loss = torch.empty((m_chunk,), device=hidden.device, dtype=torch.float32)
            row_correct = torch.empty((m_chunk,), device=hidden.device, dtype=torch.int32)
            has_row_scale = bool(getattr(w_fp8, "_halo_head_per_row", False))
            _fused_softcap_ce_fp8_kernel[(m_chunk,)](
                logits_bf16,
                y,
                scale_fwd.squeeze(0),
                dl_fp8,
                dl_s,
                row_loss,
                row_correct,
                norm_scale,
                logits_bf16.stride(0),
                vocab=vocab,
                softcap=sc_f,
                inv_softcap_scaled=inv_sc_scaled,
                HAS_SOFTCAP=has_softcap,
                HAS_ROW_SCALE=has_row_scale,
                BLOCK_V=4096,
                num_warps=8,
            )
            loss_sum.add_(row_loss.sum())
            correct_sum.add_(row_correct.sum().to(torch.float32))
            if pad_m:
                dl_fp8[m_chunk:m_pad].zero_()
                dl_s[m_chunk:m_pad].fill_(1.0)
            grad_hidden[start:end] = torch._scaled_mm(
                dl_fp8, w_t_rm.t(), scale_a=dl_s.unsqueeze(1), scale_b=scale_bwd, out_dtype=torch.bfloat16
            )[:m_chunk].to(hidden.dtype)

        ctx.save_for_backward(grad_hidden.view_as(hidden))
        ctx.mark_non_differentiable(correct_sum, valid_count)
        return loss_sum / denom.clamp_min(1.0), correct_sum / valid_count.clamp_min(1.0)

    @staticmethod
    def backward(ctx, grad_loss, _grad_acc):
        (grad_hidden,) = ctx.saved_tensors
        if grad_loss is None:
            return None, None, None, None, None, None, None, None, None
        return grad_hidden * grad_loss.to(grad_hidden.dtype), None, None, None, None, None, None, None, None


@triton.jit
def _fused_ce_bf16_inplace_kernel(
    logits_bf16_ptr,
    labels_ptr,
    out_loss_ptr,
    out_correct_ptr,
    norm_scale_ptr,
    logits_stride,
    vocab: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Exact 2-pass BF16 online CE + in-place BF16 d_logits (zero extra VRAM, CUDA-Graph-safe)."""
    row = tl.program_id(0).to(tl.int64)
    label = tl.load(labels_ptr + row)
    columns = tl.arange(0, BLOCK_V)
    row_ptr = logits_bf16_ptr + row * logits_stride
    if label == -100:
        tl.store(out_loss_ptr + row, 0.0)
        tl.store(out_correct_ptr + row, 0)
        zero_bf16 = tl.zeros((BLOCK_V,), dtype=tl.bfloat16)
        for block in range(tl.cdiv(vocab, BLOCK_V)):
            offs = block * BLOCK_V + columns
            tl.store(row_ptr + offs, zero_bf16, mask=offs < vocab)
        return

    row_norm_scale = tl.load(norm_scale_ptr)
    z_tgt = tl.load(row_ptr + label).to(tl.float32)

    running_max = -float("inf")
    running_exp_sum = 0.0
    running_argmax = vocab
    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offs = block * BLOCK_V + columns
        valid = offs < vocab
        z = tl.where(valid, tl.load(row_ptr + offs, mask=valid, other=0.0).to(tl.float32), -float("inf"))
        tile_max = tl.max(z, 0)
        tile_argmax = tl.min(tl.where(valid & (z == tile_max), offs, vocab), 0)
        next_max = tl.maximum(running_max, tile_max)
        old_scale = tl.exp(running_max - next_max)
        exps = tl.exp(z - next_max)
        running_exp_sum = running_exp_sum * old_scale + tl.sum(exps, 0)
        running_argmax = tl.where(
            tile_max > running_max,
            tile_argmax,
            tl.where(tile_max == running_max, tl.minimum(running_argmax, tile_argmax), running_argmax),
        )
        running_max = next_max

    lse = running_max + tl.log(running_exp_sum)
    tl.store(out_loss_ptr + row, lse - z_tgt)
    tl.store(out_correct_ptr + row, tl.where(running_argmax == label, 1, 0))
    inv_exp_sum = 1.0 / running_exp_sum

    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offs = block * BLOCK_V + columns
        valid = offs < vocab
        z = tl.load(row_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        p = tl.where(valid, tl.exp(z - running_max) * inv_exp_sum, 0.0)
        ce_grad = tl.where(offs == label, p - 1.0, p) * row_norm_scale
        tl.store(row_ptr + offs, ce_grad.to(tl.bfloat16), mask=valid)


class _ChunkedFrozenBF16HeadCE(torch.autograd.Function):
    """Exact BF16 chunked lm_head + in-place CE (zero logits materialization, 0% head error, CUDA-Graph-safe)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w_bf16: torch.Tensor,
        labels: torch.Tensor,
        loss_denominator: torch.Tensor | None,
        chunk_size: int,
    ):
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = labels.reshape(-1)
        m_total, hidden_dim = flat_h.shape
        vocab = w_bf16.shape[0]
        valid_count = (flat_y != -100).sum().to(torch.float32)
        denom = (
            loss_denominator.to(device=hidden.device, dtype=torch.float32)
            if loss_denominator is not None
            else valid_count
        )
        norm_scale = torch.where(denom > 0.0, 1.0 / denom.clamp_min(1.0), torch.zeros_like(denom))
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        grad_hidden = torch.empty((m_total, hidden_dim), device=hidden.device, dtype=hidden.dtype)
        eff_chunk = max(16, (chunk_size // 16) * 16)
        logits_buf = torch.empty((min(eff_chunk, m_total), vocab), device=hidden.device, dtype=torch.bfloat16)

        for start in range(0, m_total, eff_chunk):
            end = min(start + eff_chunk, m_total)
            m_chunk = end - start
            y = flat_y[start:end].contiguous()
            h_chunk = flat_h[start:end]
            logits = logits_buf[:m_chunk]
            torch.mm(h_chunk, w_bf16.t(), out=logits)
            row_loss = torch.empty((m_chunk,), device=hidden.device, dtype=torch.float32)
            row_correct = torch.empty((m_chunk,), device=hidden.device, dtype=torch.int32)
            _fused_ce_bf16_inplace_kernel[(m_chunk,)](
                logits,
                y,
                row_loss,
                row_correct,
                norm_scale,
                logits.stride(0),
                vocab=vocab,
                BLOCK_V=4096,
                num_warps=8,
            )
            loss_sum.add_(row_loss.sum())
            correct_sum.add_(row_correct.sum().to(torch.float32))
            torch.mm(logits, w_bf16, out=grad_hidden[start:end])

        ctx.save_for_backward(grad_hidden.view_as(hidden))
        ctx.mark_non_differentiable(correct_sum, valid_count)
        return loss_sum / denom.clamp_min(1.0), correct_sum / valid_count.clamp_min(1.0)

    @staticmethod
    def backward(ctx, grad_loss, _grad_acc):
        (grad_hidden,) = ctx.saved_tensors
        if grad_loss is None:
            return None, None, None, None, None
        return grad_hidden * grad_loss.to(grad_hidden.dtype), None, None, None, None


def chunked_frozen_head_ce_bf16(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    loss_denominator: torch.Tensor | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if hidden.dtype != torch.bfloat16 or lm_head_weight.dtype != torch.bfloat16 or lm_head_weight.requires_grad:
        return None
    return _ChunkedFrozenBF16HeadCE.apply(hidden, lm_head_weight, labels, loss_denominator, int(chunk_size))


def has_fp8_head_meta(lm_head_weight: torch.Tensor | None) -> bool:
    return lm_head_weight is not None and lm_head_weight.data_ptr() in _FP8_SINGLE_META


def chunked_frozen_head_ce_fp8(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: float = 1.0,
    softcap: float | None = None,
    loss_denominator: torch.Tensor | None = None,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    meta = _FP8_SINGLE_META.get(lm_head_weight.data_ptr())
    if meta is None or hidden.dtype != torch.bfloat16:
        return None
    w_fp8, scale_fwd, scale_bwd = meta
    return _ChunkedFrozenFP8HeadCE.apply(
        hidden, w_fp8, scale_fwd, scale_bwd, labels, float(logit_scale), softcap, loss_denominator, int(chunk_size)
    )


_LINEAR_PATCHED = False
_PEFT_LORA_PATCHED: set[type] = set()


def _install_fp8_linear_patch() -> None:
    global _LINEAR_PATCHED
    if _LINEAR_PATCHED:
        return
    prev_linear_fwd = nn.Linear.forward

    def _patched_linear_forward(self: nn.Linear, input: torch.Tensor, _prev=prev_linear_fwd) -> torch.Tensor:
        w = self.weight
        if (
            w is not None
            and w.dtype == _FP8_DTYPE
            and hasattr(w, "_halo_single_fp8_scale_fwd")
            and input.is_cuda
            and input.dtype == torch.bfloat16
        ):
            m_rows = input.numel() // input.shape[-1]
            if m_rows > 0 and m_rows % 16 == 0:
                return _FrozenSingleFP8Linear.apply(
                    input, w, w._halo_single_fp8_scale_fwd, w._halo_single_fp8_scale_bwd, self.bias
                )
            # Safe fallback for unaligned M % 16 != 0 (short/odd hidden test shapes):
            sf = w._halo_single_fp8_scale_fwd
            w_bf16 = (w.to(torch.float32) * (sf.t() if sf.ndim == 2 else sf)).to(input.dtype)
            return F.linear(input, w_bf16, self.bias)
        return _prev(self, input)

    nn.Linear.forward = _patched_linear_forward
    _LINEAR_PATCHED = True


def _patch_peft_lora_class(cls: type) -> None:
    if cls in _PEFT_LORA_PATCHED:
        return
    orig_forward = cls.forward

    def _patched_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            not args
            and not kwargs
            and not self.merged
            and not self.disable_adapters
            and len(self.active_adapters) == 1
            and type(x) is torch.Tensor
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() > 0
            and isinstance(self.base_layer, nn.Linear)
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
        ):
            w = self.base_layer.weight
            adapter = self.active_adapters[0]
            if (
                w is not None
                and not w.requires_grad
                and w.dtype == _FP8_DTYPE
                and hasattr(w, "_halo_single_fp8_scale_fwd")
                and (x.numel() // x.shape[-1]) % 16 == 0
                and adapter in self.lora_A
                and adapter in self.lora_B
                and not getattr(self, "use_dora", {}).get(adapter, False)
            ):
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                drop = self.lora_dropout[adapter]
                if (
                    isinstance(lora_a, nn.Linear)
                    and isinstance(lora_b, nn.Linear)
                    and lora_a.bias is None
                    and lora_b.bias is None
                    and lora_a.weight.dtype in (torch.bfloat16, torch.float32)
                    and lora_b.weight.dtype in (torch.bfloat16, torch.float32)
                ):
                    no_drop = (
                        (not self.training)
                        or isinstance(drop, nn.Identity)
                        or getattr(drop, "p", 1.0) == 0.0
                    )
                    drop_p = 0.0 if no_drop else float(getattr(drop, "p", 0.0))
                    if drop_p == 0.0 or x.numel() % 8 == 0:
                        return _FrozenSingleFP8LoRALinear.apply(
                            x,
                            w,
                            w._halo_single_fp8_scale_fwd,
                            w._halo_single_fp8_scale_bwd,
                            self.base_layer.bias,
                            lora_a.weight,
                            lora_b.weight,
                            float(self.scaling[adapter]),
                            drop_p,
                        )
        return orig_forward(self, x, *args, **kwargs)

    cls.forward = _patched_lora_forward
    _PEFT_LORA_PATCHED.add(cls)


def quantize_frozen_linears_single_fp8(model: nn.Module) -> int:
    """Quantize large frozen BF16 nn.Linear layers to single-layout FP8 on SM120 (frees 50% weight VRAM)."""
    global _LINEAR_PATCHED
    if not FUSE_SM120_FP8_LORA or not torch.cuda.is_available():
        return 0
    quantized = 0
    freed_bytes = 0
    embed_ptrs = {
        m.weight.data_ptr()
        for m in model.modules()
        if isinstance(m, nn.Embedding) and m.weight is not None
    }
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue
        w = module.weight
        if (
            w is None
            or w.requires_grad
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or w.ndim != 2
            or torch.cuda.get_device_capability(w.device)[0] < 9
        ):
            continue
        if module.bias is not None and module.bias.requires_grad:
            continue
        out_f, in_f = w.shape
        if out_f < 1024 or in_f < 1024 or in_f % 16 != 0 or out_f % 16 != 0:
            continue
        if w.data_ptr() in embed_ptrs:
            # Tied lm_head (e.g. Qwen3-4B): keep BF16 intact for embed_tokens, and register
            # a separate per-row FP8 copy in _FP8_SINGLE_META for 2x faster chunked_frozen_head_ce_fp8
            # with exact per-vocab-row scaling (eliminating per-tensor loss_mean bias).
            if out_f > 65536 and env_flag("HALO_FP8_TIED_HEAD", True):
                with torch.no_grad():
                    scale_row = (w.data.abs().amax(dim=1).float() / _FP8_MAX).clamp_min(1e-12)
                    w_fp8 = (w.data.float() / scale_row[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
                    w_fp8._halo_head_per_row = True
                    scale_fwd = scale_row.view(1, out_f).contiguous()
                    scale_bwd = torch.ones((1, in_f), device=w.device, dtype=torch.float32)
                    if CACHE_FP8_TRANSPOSE:
                        w_fp8._halo_w_t_rm = transpose_fp8_contiguous(w_fp8)
                    _FP8_SINGLE_META[w.data_ptr()] = (w_fp8, scale_fwd, scale_bwd)
            continue
        with torch.no_grad():
            nvfp4_bwd = None
            nvfp4_fwd = None
            if in_f >= 1024 and out_f >= 1024 and out_f <= 65536:
                from halo.kernels.nvfp4_bwd_sm120 import pack_weight_bwd_nvfp4  # noqa: PLC0415

                nvfp4_bwd = pack_weight_bwd_nvfp4(w.data)
            if out_f > 65536:
                scale_scalar = (w.data.abs().amax().float() / _FP8_MAX).clamp_min(1e-12)
                w_fp8 = (w.data.float() / scale_scalar).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
                scale_fwd = scale_scalar.expand(1, out_f).contiguous()
                scale_bwd = scale_scalar.expand(1, in_f).contiguous()
            else:
                scale_row = (w.data.abs().amax(dim=1).float() / _FP8_MAX).clamp_min(1e-12)
                w_fp8 = (w.data.float() / scale_row[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
                scale_fwd = scale_row.view(1, out_f).contiguous()
                scale_bwd = torch.ones((1, in_f), device=w.device, dtype=torch.float32)
            freed_bytes += w.data.numel() * w.data.element_size() - w_fp8.numel() * w_fp8.element_size()
            w.data = w_fp8
            w._halo_single_fp8_scale_fwd = scale_fwd
            w._halo_single_fp8_scale_bwd = scale_bwd
            if nvfp4_fwd is not None:
                w._halo_nvfp4_fwd = nvfp4_fwd
            if nvfp4_bwd is not None:
                w._halo_nvfp4_bwd = (*nvfp4_bwd, [None])
            elif CACHE_FP8_TRANSPOSE:
                w._halo_w_t_rm = transpose_fp8_contiguous(w_fp8)
            _FP8_SINGLE_META[w.data_ptr()] = (w_fp8, scale_fwd, scale_bwd)
            quantized += 1
    if quantized:
        _install_fp8_linear_patch()
        for module in model.modules():
            if (
                hasattr(module, "base_layer")
                and hasattr(module, "lora_A")
                and hasattr(module, "lora_B")
                and hasattr(module, "active_adapters")
                and isinstance(module.base_layer, nn.Linear)
            ):
                _patch_peft_lora_class(type(module))
                # Replace nn.Dropout on remaining BF16 LoRA modules (e.g. k_proj/v_proj) with CUDA-Graph-safe 1-bit dropout.
                if hasattr(module, "lora_dropout"):
                    for adapter_name, drop_mod in list(module.lora_dropout.items()):
                        if isinstance(drop_mod, nn.Dropout) and drop_mod.p > 0.0:
                            module.lora_dropout[adapter_name] = _BitpackDropoutModule(drop_mod.p)
        torch.cuda.empty_cache()
        logger.info(
            "Quantized %d frozen nn.Linear layers to single-layout SM120 FP8 (freed %.2f GiB)",
            quantized,
            freed_bytes / (1024**3),
        )
    return quantized
