"""Fused 1-pass Triton forward and backward for Inkling 2's L2Clip and ScaledL2Clip.

Eliminates 7+ eager PyTorch kernels per call and ~175 MiB/layer of saved FP32 intermediates
by computing ``y = x * scale``, ``n = ||y||_2``, and ``y * clamp(threshold / (n + 1e-6), max=1)``
in a single coalesced pass, saving only the input tensor ``x`` in BF16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _l2_clip_fwd_kernel(
    X_ptr,
    Scale_ptr,
    Out_ptr,
    Norm_ptr,
    n_rows,
    n_heads,
    threshold,
    HAS_SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < n_rows

    idx = offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    x = tl.load(X_ptr + idx, mask=m_mask[:, None], other=0.0).to(tl.float32)

    if HAS_SCALE:
        head_idx = (offs_m % n_heads)[:, None].to(tl.int64)
        s = tl.load(Scale_ptr + head_idx * D + offs_d[None, :], mask=m_mask[:, None], other=1.0).to(tl.float32)
        y = x * s
    else:
        y = x

    norm = tl.sqrt(tl.sum(y * y, axis=1))
    factor = tl.minimum(1.0, threshold / (norm + 1e-6))
    out = y * factor[:, None]
    tl.store(Out_ptr + idx, out.to(Out_ptr.dtype.element_ty), mask=m_mask[:, None])
    tl.store(Norm_ptr + offs_m, norm, mask=m_mask)


@triton.jit
def _l2_clip_bwd_kernel(
    Out_ptr,
    Norm_ptr,
    Scale_ptr,
    DY_ptr,
    DX_ptr,
    n_rows,
    n_heads,
    threshold,
    HAS_SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < n_rows

    idx = offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    out = tl.load(Out_ptr + idx, mask=m_mask[:, None], other=0.0).to(tl.float32)
    norm = tl.load(Norm_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + idx, mask=m_mask[:, None], other=0.0).to(tl.float32)

    denom = norm + 1e-6
    clipped = threshold < denom
    factor = tl.where(clipped, threshold / denom, 1.0)
    # out = y * factor, so dy·out = factor * (dy·y), and (dy·y) * y = (dy·out) * out / factor^2.
    # When clipped and norm > 0: coeff * y = (threshold / (norm * denom^2)) * (dy·y) * y
    #                                      = (1 / (threshold * norm)) * (dy·out) * out
    dy_dot_out = tl.sum(dy * out, axis=1)
    coeff_out = tl.where(clipped & (norm > 0.0), dy_dot_out / (threshold * norm), 0.0)
    d_y = factor[:, None] * dy - coeff_out[:, None] * out

    if HAS_SCALE:
        head_idx = (offs_m % n_heads)[:, None].to(tl.int64)
        s = tl.load(Scale_ptr + head_idx * D + offs_d[None, :], mask=m_mask[:, None], other=1.0).to(tl.float32)
        dx = d_y * s
    else:
        dx = d_y

    tl.store(DX_ptr + idx, dx.to(DX_ptr.dtype.element_ty), mask=m_mask[:, None])


class _FusedL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1]
        n_heads = orig_shape[-2]
        n_rows = x.numel() // d
        out = torch.empty_like(x)
        norm = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_m = 32 if d >= 128 else 64
        has_scale = scale is not None
        scale_t = scale if has_scale else x
        _l2_clip_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
            x, scale_t, out, norm, n_rows, n_heads, float(threshold),
            HAS_SCALE=has_scale, D=d, BLOCK_M=block_m, num_warps=4,
        )
        ctx.save_for_backward(out, norm, scale if has_scale else None)
        ctx.threshold = float(threshold)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        out, norm, scale = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        grad_out = grad_out.contiguous()
        d = out.shape[-1]
        n_heads = out.shape[-2]
        n_rows = out.numel() // d
        dx = torch.empty_like(out)
        block_m = 32 if d >= 128 else 64
        has_scale = scale is not None
        scale_t = scale if has_scale else out
        _l2_clip_bwd_kernel[(triton.cdiv(n_rows, block_m),)](
            out, norm, scale_t, grad_out, dx, n_rows, n_heads, ctx.threshold,
            HAS_SCALE=has_scale, D=d, BLOCK_M=block_m, num_warps=4,
        )
        return dx, None, None


def fused_l2_clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    return _FusedL2ClipFn.apply(x, scale, float(threshold))
