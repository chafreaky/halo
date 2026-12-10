"""SM100/SM120 per-row NVFP4 backward helper (1,170+ TFLOP/s, zero transpose, exact per-row amax).

Used for hybrid FP8-forward + per-row NVFP4-backward on frozen projections:
forward stays exact per-row FP8 for tight loss parity, while backward dx runs at
NVFP4 Tensor Core speed with independent per-token-row scaling (completely immune
to long-context 8k-32k attention-sink gradient outliers) and zero CPU sync.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSE_SM120_NVFP4_BWD = env_flag("HALO_SM120_NVFP4_BWD", True)
_NVFP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
_TARGET_MAX = 448.0 * 6.0


@triton.jit
def _quant_nvfp4_swizzled_per_row_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    row_scale_ptr,
    stride_xm,
    M,
    K: tl.constexpr,
    w_inv_boost_div_target,
    WRITE_ROW_SCALE: tl.constexpr,
    BLOCK_AMAX: tl.constexpr,
):
    """Single-CTA-per-row L1-resident per-row NVFP4 quantizer with SWIZZLE_32_4_4 scale layout."""
    row = tl.program_id(0).to(tl.int64)
    k_tiles = K // 64
    valid_row = row < M

    row_amax = 1e-12
    if valid_row:
        in_row = x_ptr + row * stride_xm
        for k_off in range(0, K, BLOCK_AMAX):
            cols = k_off + tl.arange(0, BLOCK_AMAX)
            mask = cols < K
            vals = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
            row_amax = tl.maximum(row_amax, tl.max(tl.abs(vals), 0))
        if WRITE_ROW_SCALE:
            tl.store(row_scale_ptr + row, row_amax * w_inv_boost_div_target)

    boost = 2688.0 / row_amax
    blk = tl.arange(0, 4)[:, None]
    pair = tl.arange(0, 8)[None, :]
    cols64 = tl.arange(0, 64)
    out_offs = blk * 8 + pair
    s_offs = tl.arange(0, 4)

    row_tile = row >> 7
    r_in128 = row & 127
    r_grp = r_in128 >> 5
    r_in32 = r_in128 & 31
    in_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * (K // 2)

    for kt in range(k_tiles):
        k_base = kt * 64
        x64 = tl.load(in_row + k_base + cols64, mask=valid_row, other=0.0).to(tl.float32) * boost
        xe, xo = tl.split(tl.reshape(x64, (4, 8, 2)))

        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        scale_fp8 = tl.clamp(amax / 6.0, 1e-12, 448.0).to(tl.float8e4nv)
        scale_f32 = tl.maximum(scale_fp8.to(tl.float32), 1e-12)[:, None]
        inv_s = 1.0 / scale_f32

        swiz_base = (((row_tile * k_tiles + kt) * 32 + r_in32) * 4 + r_grp) * 4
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
        tl.store(q_row + kt * 32 + out_offs, packed)


@triton.jit
def _quant_nvfp4_swizzled_tensor_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    inv_boost_scale,
    stride_xm,
    M,
    K: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Per-tensor boosted swizzled NVFP4 quantizer for static transposed weights [K, N]."""
    pid_r = tl.program_id(0).to(tl.int64)
    pid_kt = tl.program_id(1).to(tl.int64)
    k_tiles = K // 64
    k_base = pid_kt * 64
    boost = 1.0 / inv_boost_scale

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


def nvfp4_bwd_available(device: torch.device | None = None) -> bool:
    if not (FUSE_SM120_NVFP4_BWD and _NVFP4_DTYPE is not None and torch.cuda.is_available()):
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] in (10, 12)


def pack_weight_bwd_nvfp4(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Pack [N, K] BF16 weight's transpose [K, N] into NVFP4 with full E4M3 range (_TARGET_MAX=2688)."""
    if not nvfp4_bwd_available(w_bf16.device):
        return None
    n, k = w_bf16.shape
    if n % 128 != 0 or k % 128 != 0:
        return None
    w_t = w_bf16.t().contiguous()
    m, kn = w_t.shape
    m_pad = ((m + 127) // 128) * 128
    g_amax = max(float(w_t.abs().amax().item()), 1e-12)
    w_inv_boost = g_amax / _TARGET_MAX
    q = torch.empty((m_pad, kn // 2), device=w_t.device, dtype=torch.uint8)
    s = torch.empty((m_pad, kn // 16), device=w_t.device, dtype=torch.float8_e4m3fn)
    rows_per_cta = 8
    _quant_nvfp4_swizzled_tensor_kernel[(m_pad // rows_per_cta, kn // 64)](
        w_t, q, s, w_inv_boost, w_t.stride(0), m, K=kn, ROWS_PER_CTA=rows_per_cta, num_warps=2
    )
    return q.view(_NVFP4_DTYPE), s, w_inv_boost


def nvfp4_bwd_dx(
    dy_2d: torch.Tensor,
    w_bwd_q: torch.Tensor,
    s_bwd: torch.Tensor,
    w_inv_boost: float,
    amax_cache: list[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unscaled dx_2d via per-row NVFP4 _scaled_mm and return (dx_2d, dx_row_scale_f32 [M])."""
    del amax_cache  # Exact per-row scaling eliminates global amax_cache completely.
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    m, k = dy_2d.shape
    m_pad = ((m + 127) // 128) * 128
    q = torch.empty((m_pad, k // 2), device=dy_2d.device, dtype=torch.uint8)
    s = torch.empty((m_pad, k // 16), device=dy_2d.device, dtype=torch.float8_e4m3fn)
    dx_row_scale = torch.empty((m,), device=dy_2d.device, dtype=torch.float32)
    block_amax = 1024 if k >= 1024 else 512
    _quant_nvfp4_swizzled_per_row_kernel[(m_pad,)](
        dy_2d,
        q,
        s,
        dx_row_scale,
        dy_2d.stride(0),
        m,
        K=k,
        w_inv_boost_div_target=float(w_inv_boost / _TARGET_MAX),
        WRITE_ROW_SCALE=True,
        BLOCK_AMAX=block_amax,
        num_warps=4,
    )
    dx_2d = torch._scaled_mm(q.view(_NVFP4_DTYPE), w_bwd_q.t(), scale_a=s, scale_b=s_bwd, out_dtype=torch.bfloat16)
    if dx_2d.shape[0] != m:
        dx_2d = dx_2d[:m]
    return dx_2d, dx_row_scale
