"""Native SM100/SM120 FP8 FlashAttention-4 forward + exact BF16 backward wrapper (CUDA-Graph-safe).

Uses fixed power-of-two scaling (4.0) on Q/K/V (bounded by QK-Norm/RMSNorm) to run
flash_attn.cute's native FP8 forward kernel with zero host syncs and zero amax reductions,
while delegating backward to stock BF16 flash_attn.cute._flash_attn_bwd for strict loss parity.
"""

from __future__ import annotations

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper

logger = logging.getLogger(__name__)

FUSE_FP8_FA4_FWD = env_flag("HALO_FP8_FA4_FWD", False)
_SCALE = 4.0
_INV_SCALE = 0.25
_INV_SCALE_SQ = 0.0625


@triton.jit
def _scale_cast_fp8_kernel(x_ptr, out_ptr, n_elems, scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * scale
    q = tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out_ptr + offs, q, mask=mask)


def _scale_cast_fp8(x: torch.Tensor, scale: float = _SCALE) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    n = x.numel()
    block = 2048
    _scale_cast_fp8_kernel[(triton.cdiv(n, block),)](x, out, n, float(scale), BLOCK=block, num_warps=8)
    return out


class _FP8FA4VarlenFwdBF16Bwd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        softmax_scale: float,
        causal: bool,
        window_size: tuple,
        varlen: bool,
    ):
        import flash_attn.cute.interface as fac_i  # noqa: PLC0415

        q_fp8 = _scale_cast_fp8(q, _SCALE)
        k_fp8 = _scale_cast_fp8(k, _SCALE)
        v_fp8 = _scale_cast_fp8(v, _SCALE)

        with torch.no_grad():
            if varlen:
                fwd_res = fac_i._flash_attn_fwd(
                    q_fp8,
                    k_fp8,
                    v_fp8,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    softmax_scale=softmax_scale * _INV_SCALE_SQ,
                    causal=causal,
                    window_size_left=window_size[0],
                    window_size_right=window_size[1],
                    return_lse=True,
                )
            else:
                fwd_res = fac_i._flash_attn_fwd(
                    q_fp8,
                    k_fp8,
                    v_fp8,
                    softmax_scale=softmax_scale * _INV_SCALE_SQ,
                    causal=causal,
                    window_size_left=window_size[0],
                    window_size_right=window_size[1],
                    return_lse=True,
                )
        out_scaled, lse = fwd_res[0], fwd_res[1]
        if out_scaled.dtype == q.dtype:
            out = out_scaled.mul_(_INV_SCALE)
        else:
            out = (out_scaled * _INV_SCALE).to(q.dtype)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.varlen = varlen
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        import flash_attn.cute.interface as fac_i  # noqa: PLC0415

        q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        bwd_res = fac_i._flash_attn_bwd(
            q,
            k,
            v,
            out,
            dout,
            lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=ctx.window_size[0],
            window_size_right=ctx.window_size[1],
            cu_seqlens_q=cu_seqlens_q if ctx.varlen else None,
            cu_seqlens_k=cu_seqlens_k if ctx.varlen else None,
            max_seqlen_q=ctx.max_seqlen_q if ctx.varlen else None,
            max_seqlen_k=ctx.max_seqlen_k if ctx.varlen else None,
        )
        dq, dk, dv = bwd_res[0], bwd_res[1], bwd_res[2]
        return dq, dk, dv, None, None, None, None, None, None, None, None


def install_fp8_fa4_forward() -> bool:
    """Install native FP8 FA4 forward + BF16 backward wrapper on flash_attn.cute entry points (SM100/SM120)."""
    if not FUSE_FP8_FA4_FWD or not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    if cap[0] not in (10, 12):
        return False
    try:
        import flash_attn.cute.interface as fac_i  # noqa: PLC0415

        if not (hasattr(fac_i, "_flash_attn_fwd") and hasattr(fac_i, "_flash_attn_bwd")):
            return False
    except Exception:
        return False

    def _wrap(original, varlen: bool):
        @functools.wraps(original)
        def _wrapped(q, k, v, *args, **kwargs):
            if (
                not args
                and q.is_cuda
                and q.dtype == torch.bfloat16
                and k.dtype == torch.bfloat16
                and v.dtype == torch.bfloat16
                and q.shape[-1] == 128
                and kwargs.get("softcap", 0.0) in (0.0, None)
                and kwargs.get("learnable_sink") is None
                and kwargs.get("score_mod") is None
                and kwargs.get("mask_mod") is None
                and kwargs.get("block_sparse_tensors") is None
                and kwargs.get("qv") is None
                and kwargs.get("gather_kv_indices") is None
                and not kwargs.get("return_lse", False)
            ):
                seq_q = kwargs.get("max_seqlen_q") if varlen else q.shape[1]
                if seq_q is not None and seq_q >= 2048:
                    sm_scale = kwargs.get("softmax_scale")
                    if sm_scale is None:
                        sm_scale = 1.0 / math.sqrt(q.shape[-1])
                    causal = bool(kwargs.get("causal", False))
                    win = kwargs.get("window_size", (None, None))
                    if win is None:
                        win = (None, None)
                    return _FP8FA4VarlenFwdBF16Bwd.apply(
                        q,
                        k,
                        v,
                        kwargs.get("cu_seqlens_q") if varlen else None,
                        kwargs.get("cu_seqlens_k") if varlen else None,
                        kwargs.get("max_seqlen_q") if varlen else None,
                        kwargs.get("max_seqlen_k") if varlen else None,
                        float(sm_scale),
                        causal,
                        tuple(win),
                        varlen,
                    )
            return original(q, k, v, *args, **kwargs)

        return _wrapped

    return install_fa4_entry_point_wrapper(
        "_halo_fp8_fa4_fwd_wrapped",
        _wrap,
        "FP8 FA4 forward + BF16 backward wrapper",
    )
