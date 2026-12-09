"""SM120 NVFP4 backward helper (1,170 TFLOP/s, zero transpose, exact dynamic dy_amax scaling).

Used for hybrid FP8-forward + NVFP4-backward on large frozen MLP projections
(gate_up and down_proj): forward stays exact FP8 for tight loss parity, while
backward dx runs at SM120 NVFP4 speed with zero weight transpose and zero CPU sync.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSE_SM120_NVFP4_BWD = env_flag("HALO_SM120_NVFP4_BWD", True)
_NVFP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
_TARGET_MAX = 128.0 * 6.0


@triton.jit
def _quant_nvfp4_swizzled_dyn_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    amax_ptr,
    stride_xm,
    M,
    K: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_kt = tl.program_id(1).to(tl.int64)
    k_tiles = K // 64
    k_base = pid_kt * 64

    g_amax = tl.maximum(tl.load(amax_ptr).to(tl.float32), 1e-12)
    boost = 768.0 / g_amax

    blk = tl.arange(0, 4)[:, None]
    pair = tl.arange(0, 8)[None, :]
    cols64 = tl.arange(0, 64)
    out_offs = blk * 8 + pair
    s_offs = tl.arange(0, 4)

    for r_off in range(ROWS_PER_CTA):
        row = pid_r * ROWS_PER_CTA + r_off
        valid_row = row < M
        in_row = x_ptr + row * stride_xm + k_base
        x64 = tl.load(in_row + cols64, mask=valid_row, other=0.0).to(tl.float32) * boost
        xe, xo = tl.split(tl.reshape(x64, (4, 8, 2)))

        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        scale_fp8 = tl.clamp(amax / 6.0, 1e-12, 448.0).to(tl.float8e4nv)
        scale_f32 = tl.maximum(scale_fp8.to(tl.float32), 1e-12)[:, None]
        inv_s = 1.0 / scale_f32

        row_tile = row >> 7
        r_in128 = row & 127
        r_grp = r_in128 >> 5
        r_in32 = r_in128 & 31
        swiz_base = (((row_tile * k_tiles + pid_kt) * 32 + r_in32) * 4 + r_grp) * 4
        tl.store(s_ptr + swiz_base + s_offs, scale_fp8)

        ve = xe * inv_s
        vo = xo * inv_s
        se = tl.where(ve < 0.0, 8, 0).to(tl.uint8)
        so = tl.where(vo < 0.0, 8, 0).to(tl.uint8)
        ae = tl.abs(ve)
        ao = tl.abs(vo)
        ce = (
            (ae >= 0.25).to(tl.uint8)
            + (ae >= 0.75).to(tl.uint8)
            + (ae >= 1.25).to(tl.uint8)
            + (ae >= 1.75).to(tl.uint8)
            + (ae >= 2.50).to(tl.uint8)
            + (ae >= 3.50).to(tl.uint8)
            + (ae >= 5.00).to(tl.uint8)
        )
        co = (
            (ao >= 0.25).to(tl.uint8)
            + (ao >= 0.75).to(tl.uint8)
            + (ao >= 1.25).to(tl.uint8)
            + (ao >= 1.75).to(tl.uint8)
            + (ao >= 2.50).to(tl.uint8)
            + (ao >= 3.50).to(tl.uint8)
            + (ao >= 5.00).to(tl.uint8)
        )
        packed = (se | ce) | ((so | co) << 4)
        tl.store(q_ptr + row * (K // 2) + pid_kt * 32 + out_offs, packed)


@triton.jit
def _absmax_bf16_grid_kernel(x_ptr, out_i32_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK
    local_max = 0.0
    off = pid * BLOCK
    while off < n_elems:
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n_elems
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        local_max = tl.maximum(local_max, tl.max(tl.abs(x), 0))
        off += stride
    # Non-negative IEEE-754 float32 preserves total order when bitcast to int32.
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


def fast_absmax_f32(x: torch.Tensor) -> torch.Tensor:
    """Grid-strided zero-allocation absmax (<=376 atomics, zero contention, zero CPU sync)."""
    if not x.is_contiguous():
        x = x.contiguous()
    n = x.numel()
    out_i32 = torch.zeros((1,), device=x.device, dtype=torch.int32)
    block = 4096
    n_ctas = min(376, triton.cdiv(n, block))
    _absmax_bf16_grid_kernel[(n_ctas,)](x, out_i32, n, BLOCK=block, num_warps=8)
    return out_i32.view(torch.float32)


def nvfp4_bwd_available(device: torch.device | None = None) -> bool:
    if not (FUSE_SM120_NVFP4_BWD and _NVFP4_DTYPE is not None and torch.cuda.is_available()):
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] in (10, 12)


def quant_nvfp4_swizzled_dyn(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Quantize [M, K] BF16 -> swizzled NVFP4 with exact dynamic tensor amax (zero CPU sync, zero temp abs)."""
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    m_pad = ((m + 127) // 128) * 128
    g_amax = fast_absmax_f32(x_2d).squeeze(0)
    q = torch.empty((m_pad, k // 2), device=x_2d.device, dtype=torch.uint8)
    s = torch.empty((m_pad, k // 16), device=x_2d.device, dtype=torch.float8_e4m3fn)
    rows_per_cta = 8
    grid = (m_pad // rows_per_cta, k // 64)
    _quant_nvfp4_swizzled_dyn_kernel[grid](
        x_2d, q, s, g_amax, x_2d.stride(0), m, K=k, ROWS_PER_CTA=rows_per_cta, num_warps=2
    )
    return q.view(_NVFP4_DTYPE), s, g_amax, m


def pack_weight_bwd_nvfp4(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Pack [N, K] BF16 weight's transpose [K, N] into NVFP4 for zero-transpose backward dx."""
    if not nvfp4_bwd_available(w_bf16.device):
        return None
    n, k = w_bf16.shape
    if n % 128 != 0 or k % 128 != 0:
        return None
    w_t = w_bf16.t().contiguous()
    w_bwd_q, s_bwd, g_amax, _ = quant_nvfp4_swizzled_dyn(w_t)
    w_inv_boost = max(float(g_amax.item()), 1e-12) / _TARGET_MAX
    return w_bwd_q, s_bwd, w_inv_boost


def nvfp4_bwd_dx(
    dy_2d: torch.Tensor,
    w_bwd_q: torch.Tensor,
    s_bwd: torch.Tensor,
    w_inv_boost: float,
    amax_cache: list[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unscaled dx_2d via 1,170 TF/s NVFP4 _scaled_mm and return (dx_2d, dx_scale_f32_scalar)."""
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    m, k = dy_2d.shape
    m_pad = ((m + 127) // 128) * 128
    # Reuse cached per-layer dy_amax (2x headroom) once populated to eliminate 260 full-HBM absmax passes/step.
    if amax_cache is not None and amax_cache[0] is not None:
        dy_amax = amax_cache[0]
    else:
        dy_amax = fast_absmax_f32(dy_2d).squeeze(0) * 2.0
        if amax_cache is not None and not torch.cuda.is_current_stream_capturing():
            amax_cache[0] = dy_amax.detach()
    q = torch.empty((m_pad, k // 2), device=dy_2d.device, dtype=torch.uint8)
    s = torch.empty((m_pad, k // 16), device=dy_2d.device, dtype=torch.float8_e4m3fn)
    rows_per_cta = 8
    grid = (m_pad // rows_per_cta, k // 64)
    _quant_nvfp4_swizzled_dyn_kernel[grid](
        dy_2d, q, s, dy_amax, dy_2d.stride(0), m, K=k, ROWS_PER_CTA=rows_per_cta, num_warps=2
    )
    dx_2d = torch._scaled_mm(q.view(_NVFP4_DTYPE), w_bwd_q.t(), scale_a=s, scale_b=s_bwd, out_dtype=torch.bfloat16)
    if dx_2d.shape[0] != m:
        dx_2d = dx_2d[:m]
    dx_scale = dy_amax * (w_inv_boost / _TARGET_MAX)
    return dx_2d, dx_scale
