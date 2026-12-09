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
    even_offs = blk * 16 + pair * 2
    odd_offs = even_offs + 1
    out_offs = blk * 8 + pair
    s_offs = tl.arange(0, 4)

    for r_off in range(ROWS_PER_CTA):
        row = pid_r * ROWS_PER_CTA + r_off
        valid_row = row < M
        in_row = x_ptr + row * stride_xm + k_base
        xe = tl.load(in_row + even_offs, mask=valid_row, other=0.0).to(tl.float32) * boost
        xo = tl.load(in_row + odd_offs, mask=valid_row, other=0.0).to(tl.float32) * boost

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


def nvfp4_bwd_available() -> bool:
    return bool(FUSE_SM120_NVFP4_BWD and _NVFP4_DTYPE is not None and torch.cuda.is_available())


def quant_nvfp4_swizzled_dyn(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Quantize [M, K] BF16 -> swizzled NVFP4 with exact dynamic tensor amax (zero CPU sync)."""
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    m_pad = ((m + 127) // 128) * 128
    g_amax = x_2d.abs().amax().float().clamp_min(1e-12)
    q = torch.empty((m_pad, k // 2), device=x_2d.device, dtype=torch.uint8)
    s = torch.empty((m_pad, k // 16), device=x_2d.device, dtype=torch.float8_e4m3fn)
    rows_per_cta = 4
    grid = (m_pad // rows_per_cta, k // 64)
    _quant_nvfp4_swizzled_dyn_kernel[grid](
        x_2d, q, s, g_amax, x_2d.stride(0), m, K=k, ROWS_PER_CTA=rows_per_cta, num_warps=4
    )
    return q.view(_NVFP4_DTYPE), s, g_amax, m


def pack_weight_bwd_nvfp4(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Pack [N, K] BF16 weight's transpose [K, N] into NVFP4 for zero-transpose backward dx."""
    if not nvfp4_bwd_available():
        return None
    n, k = w_bf16.shape
    if n % 128 != 0 or k % 128 != 0:
        return None
    w_t = w_bf16.t().contiguous()
    w_bwd_q, s_bwd, g_amax, _ = quant_nvfp4_swizzled_dyn(w_t)
    w_inv_boost = float(g_amax.item()) / _TARGET_MAX
    return w_bwd_q, s_bwd, w_inv_boost


def nvfp4_bwd_dx(
    dy_2d: torch.Tensor,
    w_bwd_q: torch.Tensor,
    s_bwd: torch.Tensor,
    w_inv_boost: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unscaled dx_2d via 1,170 TF/s NVFP4 _scaled_mm and return (dx_2d, dx_scale_f32_scalar)."""
    dy_q, dy_s, dy_amax, m = quant_nvfp4_swizzled_dyn(dy_2d)
    dx_2d = torch._scaled_mm(dy_q, w_bwd_q.t(), scale_a=dy_s, scale_b=s_bwd, out_dtype=torch.bfloat16)
    if dx_2d.shape[0] != m:
        dx_2d = dx_2d[:m]
    dx_scale = dy_amax * (w_inv_boost / _TARGET_MAX)
    return dx_2d, dx_scale
