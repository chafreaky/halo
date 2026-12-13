"""Fused Triton kernels for Muse-Glimmer-30B (CenteredRMSNorm, RMSNorm, SwiGLU).

Replaces eager PyTorch FP32-cast RMSNorm and SwiGLU ops with single-pass Triton
kernels that keep exact FP32 internal math while saving only BF16 inputs and
FP32 rstd (cutting activation memory by ~700 MiB/layer at 4096x1).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.frozen_fp8_linear_sm120 import (
    add_bitpack_dropout_bwd_inplace,
    add_bitpack_dropout_dual_bwd_inplace,
    add_bitpack_dropout_triple_bwd_inplace,
    bitpack_dropout_dual_fwd,
    bitpack_dropout_fwd,
    bitpack_dropout_triple_fwd,
    dequant_fp8_bitpack_masked_bf16,
    dequant_row_fp8_bf16,
    quant_row_fp8,
    quant_row_fp8_scaled,
    transpose_fp8_contiguous,
)

logger = logging.getLogger(__name__)

FUSE_MUSE_GLIMMER = env_flag("HALO_FUSE_MUSE_GLIMMER", True)
_PATCHED_CLASSES: set[type] = set()


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_xm,
    stride_ym,
    D: tl.constexpr,
    eps,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    out = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if CENTERED:
            out = out * (1.0 + w)
        else:
            out = out * w
    tl.store(y_ptr + row * stride_ym + cols, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        g = dy * (1.0 + w) if CENTERED else dy * w
    else:
        g = dy
    dot = tl.sum(g * x, axis=0)
    c = (dot / D) * rstd * rstd
    dx = (g - x * c) * rstd
    tl.store(dx_ptr + row * stride_dxm + cols, dx.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_fwd_multirow_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_xm,
    stride_ym,
    M,
    D: tl.constexpr,
    eps,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < M
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + rows[:, None] * stride_xm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=1) / D
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    out = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if CENTERED:
            out = out * (1.0 + w[None, :])
        else:
            out = out * w[None, :]
    tl.store(y_ptr + rows[:, None] * stride_ym + cols[None, :], out.to(tl.bfloat16), mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_multirow_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    stride_dym,
    stride_xm,
    stride_dxm,
    M,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < M
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    dy = tl.load(dy_ptr + rows[:, None] * stride_dym + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + rows[:, None] * stride_xm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        g = dy * (1.0 + w[None, :]) if CENTERED else dy * w[None, :]
    else:
        g = dy
    dot = tl.sum(g * x, axis=1)
    c = (dot / D) * rstd * rstd
    dx = (g - x * c[:, None]) * rstd[:, None]
    tl.store(dx_ptr + rows[:, None] * stride_dxm + cols[None, :], dx.to(tl.bfloat16), mask=mask)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, centered: bool):
        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.reshape(-1, d)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        m = x_2d.shape[0]
        y_2d = torch.empty((m, d), device=x.device, dtype=torch.bfloat16)
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(d)
        has_weight = weight is not None
        w_arg = weight if has_weight else x_2d
        if block_d <= 256 and m >= 64:
            rows_per_cta = 16 if block_d <= 128 else 8
            _rmsnorm_fwd_multirow_kernel[(triton.cdiv(m, rows_per_cta),)](
                x_2d,
                w_arg,
                y_2d,
                rstd,
                x_2d.stride(0),
                y_2d.stride(0),
                m,
                D=d,
                eps=float(eps),
                HAS_WEIGHT=has_weight,
                CENTERED=centered,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )
        else:
            num_warps = 2 if block_d <= 256 else (4 if block_d <= 2048 else 8)
            _rmsnorm_fwd_kernel[(m,)](
                x_2d,
                w_arg,
                y_2d,
                rstd,
                x_2d.stride(0),
                y_2d.stride(0),
                D=d,
                eps=float(eps),
                HAS_WEIGHT=has_weight,
                CENTERED=centered,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        save_fp8 = (not has_weight or not weight.requires_grad) and d >= 1024 and (m * d) >= 65536 * 2048
        if save_fp8:
            x_fp8, x_s = quant_row_fp8(x_2d)
            ctx.save_for_backward(x_fp8, x_s, rstd, weight if has_weight else torch.empty(0, device=x.device))
            ctx.saved_fp8 = True
        else:
            ctx.save_for_backward(x_2d, rstd, weight if has_weight else torch.empty(0, device=x.device))
            ctx.saved_fp8 = False
        ctx.has_weight = has_weight
        ctx.centered = centered
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.saved_fp8:
            x_fp8, x_s, rstd, weight = ctx.saved_tensors
            x_2d = dequant_row_fp8_bf16(x_fp8, x_s)
        else:
            x_2d, rstd, weight = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        d = orig_shape[-1]
        dy_2d = grad_output.reshape(-1, d)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        m = dy_2d.shape[0]
        dx_2d = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty((m, d), device=dy_2d.device, dtype=torch.bfloat16)
            block_d = triton.next_power_of_2(d)
            w_arg = weight if ctx.has_weight else dy_2d
            if block_d <= 256 and m >= 64:
                rows_per_cta = 16 if block_d <= 128 else 8
                _rmsnorm_bwd_dx_multirow_kernel[(triton.cdiv(m, rows_per_cta),)](
                    dy_2d,
                    x_2d,
                    w_arg,
                    rstd,
                    dx_2d,
                    dy_2d.stride(0),
                    x_2d.stride(0),
                    dx_2d.stride(0),
                    m,
                    D=d,
                    HAS_WEIGHT=ctx.has_weight,
                    CENTERED=ctx.centered,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_D=block_d,
                    num_warps=4,
                )
            else:
                num_warps = 2 if block_d <= 256 else (4 if block_d <= 2048 else 8)
                _rmsnorm_bwd_dx_kernel[(m,)](
                    dy_2d,
                    x_2d,
                    w_arg,
                    rstd,
                    dx_2d,
                    dy_2d.stride(0),
                    x_2d.stride(0),
                    dx_2d.stride(0),
                    D=d,
                    HAS_WEIGHT=ctx.has_weight,
                    CENTERED=ctx.centered,
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
            dx_2d = dx_2d.reshape(orig_shape)
        dw = None
        if ctx.has_weight and ctx.needs_input_grad[1]:
            dw = ((dy_2d.float() * x_2d.float()) * rstd.unsqueeze(1)).sum(dim=0).to(weight.dtype)
        return dx_2d, dw, None, None


@triton.jit
def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    out = (g * s) * u
    tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(dy_ptr, gate_ptr, up_ptr, dg_ptr, du_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    silu_g = g * s
    du = dy * silu_g
    dg = dy * u * (s * (1.0 + g * (1.0 - s)))
    tl.store(dg_ptr + offs, dg.to(tl.bfloat16), mask=mask)
    tl.store(du_ptr + offs, du.to(tl.bfloat16), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n = g_c.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _swiglu_fwd_kernel[grid](g_c, u_c, out, n, BLOCK=block, num_warps=4)
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        dy = grad_output.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        n = g_c.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _swiglu_bwd_kernel[grid](dy, g_c, u_c, dg, du, n, BLOCK=block, num_warps=4)
        return dg, du


@triton.jit
def _swiglu_fwd_2d_kernel(gu_ptr, out_ptr, stride_gum, stride_om, I: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    g = tl.load(gu_ptr + row * stride_gum + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * stride_gum + I + cols, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + row * stride_om + cols, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bwd_packed_fp8_kernel(
    dy_ptr,
    gu_fp8_ptr,
    gu_s_ptr,
    dgu_ptr,
    stride_dym,
    stride_gum,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    s_row = tl.load(gu_s_ptr + row)
    dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gu_fp8_ptr + row * stride_gum + cols, mask=mask, other=0.0).to(tl.float32) * s_row
    u = tl.load(gu_fp8_ptr + row * stride_gum + I + cols, mask=mask, other=0.0).to(tl.float32) * s_row
    s = tl.sigmoid(g)
    du = dy * (g * s)
    dg = dy * u * (s * (1.0 + g * (1.0 - s)))
    tl.store(dgu_ptr + row * stride_gum + cols, dg.to(tl.bfloat16), mask=mask)
    tl.store(dgu_ptr + row * stride_gum + I + cols, du.to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_bwd_packed_bf16_kernel(
    dy_ptr,
    gu_bf16_ptr,
    dgu_ptr,
    stride_dym,
    stride_gum,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    dy = tl.load(dy_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gu_bf16_ptr + row * stride_gum + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_bf16_ptr + row * stride_gum + I + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    du = dy * (g * s)
    dg = dy * u * (s * (1.0 + g * (1.0 - s)))
    tl.store(dgu_ptr + row * stride_gum + cols, dg.to(tl.bfloat16), mask=mask)
    tl.store(dgu_ptr + row * stride_gum + I + cols, du.to(tl.bfloat16), mask=mask)


class _FusedGateUpSwiGLU(torch.autograd.Function):
    """Fused gate_proj + up_proj single-GEMM FP8 + LoRA + SwiGLU (1 fwd GEMM, 1 bwd dx GEMM)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        scale_fwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        la_g: torch.Tensor,
        lb_g: torch.Tensor,
        scale_g: float,
        drop_g: float,
        la_u: torch.Tensor,
        lb_u: torch.Tensor,
        scale_u: float,
        drop_u: float,
    ):
        orig_shape = x.shape
        h_dim = orig_shape[-1]
        i_dim = w_gu_fp8.shape[0] // 2
        x_2d = x.reshape(-1, h_dim)
        m = x_2d.shape[0]

        import halo.kernels.frozen_fp8_linear_sm120 as _fp8_mod  # noqa: PLC0415

        nvfp4_fwd = getattr(w_gu_fp8, "_halo_nvfp4_fwd", None)
        if nvfp4_fwd is not None:
            from halo.kernels.nvfp4_bwd_sm120 import nvfp4_fwd_mm  # noqa: PLC0415

            w_fwd_q, s_fwd_q, w_inv_f = nvfp4_fwd
            gu_2d, out_beta = nvfp4_fwd_mm(x_2d, w_fwd_q, s_fwd_q, w_inv_f)
            a_fp8, a_s = (None, None) if _fp8_mod.SAVE_BF16_LORA_ACT else quant_row_fp8(x_2d)
        else:
            a_fp8, a_s = quant_row_fp8(x_2d)
            gu_2d = torch._scaled_mm(
                a_fp8, w_gu_fp8.t(), scale_a=a_s.unsqueeze(1), scale_b=scale_fwd, out_dtype=torch.bfloat16
            )
            out_beta = 1.0

        la_g_bf16 = la_g if la_g.dtype == torch.bfloat16 else la_g.to(torch.bfloat16)
        lb_g_bf16 = lb_g if lb_g.dtype == torch.bfloat16 else lb_g.to(torch.bfloat16)
        la_u_bf16 = la_u if la_u.dtype == torch.bfloat16 else la_u.to(torch.bfloat16)
        lb_u_bf16 = lb_u if lb_u.dtype == torch.bfloat16 else lb_u.to(torch.bfloat16)

        if drop_g > 0.0 and drop_u > 0.0:
            xl_g, mask_g, xl_u, mask_u = bitpack_dropout_dual_fwd(x_2d, drop_g, drop_u)
        else:
            empty_u8 = torch.empty(0, device=x.device, dtype=torch.uint8)
            xl_g, mask_g = bitpack_dropout_fwd(x_2d, drop_g) if drop_g > 0.0 else (x_2d, empty_u8)
            xl_u, mask_u = bitpack_dropout_fwd(x_2d, drop_u) if drop_u > 0.0 else (x_2d, empty_u8)
        h_g = F.linear(xl_g, la_g_bf16)
        torch.addmm(gu_2d[:, :i_dim], h_g, lb_g_bf16.t(), beta=out_beta, alpha=scale_g, out=gu_2d[:, :i_dim])
        h_u = F.linear(xl_u, la_u_bf16)
        torch.addmm(gu_2d[:, i_dim:], h_u, lb_u_bf16.t(), beta=out_beta, alpha=scale_u, out=gu_2d[:, i_dim:])

        out_2d = torch.empty((m, i_dim), device=x.device, dtype=torch.bfloat16)
        block = 1024
        _swiglu_fwd_2d_kernel[(m, triton.cdiv(i_dim, block))](
            gu_2d, out_2d, gu_2d.stride(0), out_2d.stride(0), I=i_dim, BLOCK=block, num_warps=4
        )
        import halo.kernels.frozen_fp8_linear_sm120 as _fp8_mod  # noqa: PLC0415

        if _fp8_mod.SAVE_BF16_LORA_ACT:
            ctx.save_for_backward(
                gu_2d,
                xl_g,
                xl_u,
                mask_g,
                h_g,
                mask_u,
                h_u,
                w_gu_fp8,
                scale_fwd,
                scale_bwd,
                la_g_bf16,
                lb_g_bf16,
                la_u_bf16,
                lb_u_bf16,
            )
            ctx.saved_bf16 = True
        else:
            gu_fp8, gu_s = quant_row_fp8(gu_2d)
            # Save already-computed a_fp8/a_s (26 MiB) instead of BF16 xl_g + xl_u (104 MiB) -> frees 4.06 GiB across 52 layers.
            ctx.save_for_backward(
                gu_fp8,
                gu_s,
                a_fp8,
                a_s,
                mask_g,
                h_g,
                mask_u,
                h_u,
                w_gu_fp8,
                scale_fwd,
                scale_bwd,
                la_g_bf16,
                lb_g_bf16,
                la_u_bf16,
                lb_u_bf16,
            )
            ctx.saved_bf16 = False
        ctx.orig_shape = orig_shape
        ctx.i_dim = i_dim
        ctx.scale_g = scale_g
        ctx.drop_g = drop_g
        ctx.scale_u = scale_u
        ctx.drop_u = drop_u
        ctx.la_g_dtype = la_g.dtype
        ctx.lb_g_dtype = lb_g.dtype
        ctx.la_u_dtype = la_u.dtype
        ctx.lb_u_dtype = lb_u.dtype
        return out_2d.reshape(*orig_shape[:-1], i_dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.saved_bf16:
            (
                gu_2d,
                xl_g,
                xl_u,
                mask_g,
                h_g,
                mask_u,
                h_u,
                w_gu_fp8,
                scale_fwd,
                scale_bwd,
                la_g_bf16,
                lb_g_bf16,
                la_u_bf16,
                lb_u_bf16,
            ) = ctx.saved_tensors
            gu_fp8 = gu_s = a_fp8 = a_s = None
        else:
            (
                gu_fp8,
                gu_s,
                a_fp8,
                a_s,
                mask_g,
                h_g,
                mask_u,
                h_u,
                w_gu_fp8,
                scale_fwd,
                scale_bwd,
                la_g_bf16,
                lb_g_bf16,
                la_u_bf16,
                lb_u_bf16,
            ) = ctx.saved_tensors
            gu_2d = xl_g = xl_u = None
        i_dim = ctx.i_dim
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, i_dim)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        m = dy_2d.shape[0]

        d_gu_2d = torch.empty((m, 2 * i_dim), device=dy_2d.device, dtype=torch.bfloat16)
        block = 1024
        if gu_2d is not None:
            _swiglu_bwd_packed_bf16_kernel[(m, triton.cdiv(i_dim, block))](
                dy_2d, gu_2d, d_gu_2d, dy_2d.stride(0), gu_2d.stride(0), I=i_dim, BLOCK=block, num_warps=4
            )
        else:
            _swiglu_bwd_packed_fp8_kernel[(m, triton.cdiv(i_dim, block))](
                dy_2d, gu_fp8, gu_s, d_gu_2d, dy_2d.stride(0), gu_fp8.stride(0), I=i_dim, BLOCK=block, num_warps=4
            )
        dg_2d = d_gu_2d[:, :i_dim]
        du_2d = d_gu_2d[:, i_dim:]

        d_lb_g = None
        if ctx.needs_input_grad[5]:
            d_lb_g = torch.mm(dg_2d.t(), h_g)
            if ctx.scale_g != 1.0:
                d_lb_g.mul_(ctx.scale_g)
            if d_lb_g.dtype != ctx.lb_g_dtype:
                d_lb_g = d_lb_g.to(ctx.lb_g_dtype)
        dh_g = torch.mm(dg_2d, lb_g_bf16)
        if ctx.scale_g != 1.0:
            dh_g.mul_(ctx.scale_g)
        xl_shared = None
        if (xl_g is None or xl_u is None) and (ctx.drop_g == 0.0 or ctx.drop_u == 0.0) and (
            ctx.needs_input_grad[4] or ctx.needs_input_grad[8]
        ):
            xl_shared = dequant_row_fp8_bf16(a_fp8, a_s)
        d_la_g = None
        if ctx.needs_input_grad[4]:
            if xl_g is None:
                xl_g = (
                    dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, mask_g, ctx.drop_g)
                    if ctx.drop_g > 0.0
                    else xl_shared
                )
            d_la_g = torch.mm(dh_g.t(), xl_g)
            if d_la_g.dtype != ctx.la_g_dtype:
                d_la_g = d_la_g.to(ctx.la_g_dtype)

        d_lb_u = None
        if ctx.needs_input_grad[9]:
            d_lb_u = torch.mm(du_2d.t(), h_u)
            if ctx.scale_u != 1.0:
                d_lb_u.mul_(ctx.scale_u)
            if d_lb_u.dtype != ctx.lb_u_dtype:
                d_lb_u = d_lb_u.to(ctx.lb_u_dtype)
        dh_u = torch.mm(du_2d, lb_u_bf16)
        if ctx.scale_u != 1.0:
            dh_u.mul_(ctx.scale_u)
        d_la_u = None
        if ctx.needs_input_grad[8]:
            if xl_u is None:
                xl_u = (
                    dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, mask_u, ctx.drop_u)
                    if ctx.drop_u > 0.0
                    else xl_shared
                )
            d_la_u = torch.mm(dh_u.t(), xl_u)
            if d_la_u.dtype != ctx.la_u_dtype:
                d_la_u = d_la_u.to(ctx.la_u_dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            nvfp4_bwd = getattr(w_gu_fp8, "_halo_nvfp4_bwd", None)
            if nvfp4_bwd is not None:
                from halo.kernels.nvfp4_bwd_sm120 import nvfp4_bwd_dx  # noqa: PLC0415

                w_bwd_q, s_bwd, w_inv_boost, amax_cache = nvfp4_bwd
                dx_2d, dx_scale = nvfp4_bwd_dx(d_gu_2d, w_bwd_q, s_bwd, w_inv_boost, amax_cache=amax_cache)
                if ctx.drop_g > 0.0 and ctx.drop_u > 0.0:
                    add_bitpack_dropout_dual_bwd_inplace(
                        dx_2d,
                        torch.mm(dh_g, la_g_bf16),
                        mask_g,
                        ctx.drop_g,
                        torch.mm(dh_u, la_u_bf16),
                        mask_u,
                        ctx.drop_u,
                        dx_scale=dx_scale,
                    )
                else:
                    if ctx.drop_g > 0.0:
                        add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_g, la_g_bf16), mask_g, ctx.drop_g, dx_scale=dx_scale)
                    else:
                        dx_2d.mul_(dx_scale.unsqueeze(1).to(torch.bfloat16))
                        torch.addmm(dx_2d, dh_g, la_g_bf16, beta=1.0, alpha=1.0, out=dx_2d)
                    if ctx.drop_u > 0.0:
                        add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_u, la_u_bf16), mask_u, ctx.drop_u)
                    else:
                        torch.addmm(dx_2d, dh_u, la_u_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            else:
                d_gu_fp8, d_gu_s = quant_row_fp8_scaled(d_gu_2d, scale_fwd.squeeze(0))
                w_t_rm = transpose_fp8_contiguous(w_gu_fp8)
                dx_2d = torch._scaled_mm(
                    d_gu_fp8, w_t_rm.t(), scale_a=d_gu_s.unsqueeze(1), scale_b=scale_bwd, out_dtype=torch.bfloat16
                )
                if ctx.drop_g > 0.0 and ctx.drop_u > 0.0:
                    add_bitpack_dropout_dual_bwd_inplace(
                        dx_2d,
                        torch.mm(dh_g, la_g_bf16),
                        mask_g,
                        ctx.drop_g,
                        torch.mm(dh_u, la_u_bf16),
                        mask_u,
                        ctx.drop_u,
                    )
                else:
                    if ctx.drop_g > 0.0:
                        add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_g, la_g_bf16), mask_g, ctx.drop_g)
                    else:
                        torch.addmm(dx_2d, dh_g, la_g_bf16, beta=1.0, alpha=1.0, out=dx_2d)
                    if ctx.drop_u > 0.0:
                        add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_u, la_u_bf16), mask_u, ctx.drop_u)
                    else:
                        torch.addmm(dx_2d, dh_u, la_u_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            dx = dx_2d.reshape(*orig_shape)

        return dx, None, None, None, d_la_g, d_lb_g, None, None, d_la_u, d_lb_u, None, None


def fuse_muse_gate_up_fp8(model: nn.Module) -> int:
    """Fuse MuseGlimmerTextMLP gate_proj + up_proj frozen BF16 weights into a single [2*I, H] SM120 FP8 weight."""
    if not FUSE_MUSE_GLIMMER or not torch.cuda.is_available():
        return 0
    fused = 0
    eligible_mlps = []
    for module in model.modules():
        if type(module).__name__ not in ("MuseGlimmerTextMLP", "Qwen3MLP", "LigerSwiGLUMLP"):
            continue
        gp = getattr(module, "gate_proj", None)
        up = getattr(module, "up_proj", None)
        if gp is None or up is None or not hasattr(gp, "base_layer") or not hasattr(up, "base_layer"):
            continue
        gb, ub = gp.base_layer, up.base_layer
        if not (isinstance(gb, nn.Linear) and isinstance(ub, nn.Linear)):
            continue
        wg, wu = gb.weight, ub.weight
        if (
            wg is None
            or wu is None
            or wg.requires_grad
            or wu.requires_grad
            or wg.dtype != torch.bfloat16
            or wu.dtype != torch.bfloat16
            or gb.bias is not None
            or ub.bias is not None
            or wg.shape != wu.shape
            or not wg.is_cuda
            or torch.cuda.get_device_capability(wg.device)[0] < 9
        ):
            continue
        i_dim, h_dim = wg.shape
        if i_dim % 16 != 0 or h_dim % 16 != 0:
            continue
        eligible_mlps.append((module, wg, wu, i_dim, h_dim))

    n_mlps = len(eligible_mlps)
    for idx, (module, wg, wu, i_dim, h_dim) in enumerate(eligible_mlps):
        with torch.no_grad():
            from halo.kernels.nvfp4_bwd_sm120 import pack_weight_bwd_nvfp4, pack_weight_fwd_nvfp4  # noqa: PLC0415

            w_cat = torch.cat([wg.data, wu.data], dim=0)
            nvfp4_bwd = pack_weight_bwd_nvfp4(w_cat)
            # Keep 2 edge layers on each end in exact FP8 forward for strict step-1 & loss-band parity.
            nvfp4_fwd = pack_weight_fwd_nvfp4(w_cat) if (n_mlps >= 8 and 2 <= idx < n_mlps - 2) else None
            scale_row = (w_cat.abs().amax(dim=1).float() / 448.0).clamp_min(1e-12)
            w_gu_fp8 = (w_cat.float() / scale_row[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            if nvfp4_fwd is not None:
                w_gu_fp8._halo_nvfp4_fwd = nvfp4_fwd
            if nvfp4_bwd is not None:
                w_gu_fp8._halo_nvfp4_bwd = (*nvfp4_bwd, [None])
            else:
                import halo.kernels.frozen_fp8_linear_sm120 as _fp8_mod  # noqa: PLC0415

                if _fp8_mod.CACHE_FP8_TRANSPOSE:
                    w_gu_fp8._halo_w_t_rm = transpose_fp8_contiguous(w_gu_fp8)
            scale_fwd = scale_row.view(1, 2 * i_dim).contiguous()
            scale_bwd = torch.ones((1, h_dim), device=wg.device, dtype=torch.float32)
            del w_cat
            wg.data = torch.empty(0, device=wg.device, dtype=torch.float8_e4m3fn)
            wu.data = torch.empty(0, device=wu.device, dtype=torch.float8_e4m3fn)
            module._halo_fused_gu = (w_gu_fp8, scale_fwd, scale_bwd)
            fused += 1
    if fused:
        torch.cuda.empty_cache()
        logger.info("Fused %d MuseGlimmerTextMLP gate_proj+up_proj pairs into single [2*I, H] SM120 FP8 weights", fused)
    return fused


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLU.apply(gate, up)


@triton.jit
def _rope_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    yq_ptr,
    yk_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_cb,
    stride_cs,
    stride_yqb,
    stride_yqh,
    stride_yqs,
    stride_ykb,
    stride_ykh,
    stride_yks,
    S,
    Hq: tl.constexpr,
    Hk: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    IS_BWD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // S
    s = pid % S
    d_offs = tl.arange(0, BLOCK_HALF)
    d_mask = d_offs < HALF
    cs_base = b * stride_cb + s * stride_cs
    c1 = tl.load(cos_ptr + cs_base + d_offs, mask=d_mask, other=1.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_base + HALF + d_offs, mask=d_mask, other=1.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_base + HALF + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    h_range = tl.arange(0, BLOCK_H)
    for h0 in range(0, Hq, BLOCK_H):
        h_offs = h0 + h_range
        m2d = (h_offs[:, None] < Hq) & d_mask[None, :]
        q_base = q_ptr + b * stride_qb + s * stride_qs + h_offs[:, None] * stride_qh
        x1 = tl.load(q_base + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        x2 = tl.load(q_base + HALF + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        if IS_BWD:
            y1 = x1 * c1[None, :] + x2 * s2[None, :]
            y2 = x2 * c2[None, :] - x1 * s1[None, :]
        else:
            y1 = x1 * c1[None, :] - x2 * s1[None, :]
            y2 = x2 * c2[None, :] + x1 * s2[None, :]
        yq_base = yq_ptr + b * stride_yqb + s * stride_yqs + h_offs[:, None] * stride_yqh
        tl.store(yq_base + d_offs[None, :], y1.to(tl.bfloat16), mask=m2d)
        tl.store(yq_base + HALF + d_offs[None, :], y2.to(tl.bfloat16), mask=m2d)

    for h0 in range(0, Hk, BLOCK_H):
        h_offs = h0 + h_range
        m2d = (h_offs[:, None] < Hk) & d_mask[None, :]
        k_base = k_ptr + b * stride_kb + s * stride_ks + h_offs[:, None] * stride_kh
        x1 = tl.load(k_base + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        x2 = tl.load(k_base + HALF + d_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        if IS_BWD:
            y1 = x1 * c1[None, :] + x2 * s2[None, :]
            y2 = x2 * c2[None, :] - x1 * s1[None, :]
        else:
            y1 = x1 * c1[None, :] - x2 * s1[None, :]
            y2 = x2 * c2[None, :] + x1 * s2[None, :]
        yk_base = yk_ptr + b * stride_ykb + s * stride_yks + h_offs[:, None] * stride_ykh
        tl.store(yk_base + d_offs[None, :], y1.to(tl.bfloat16), mask=m2d)
        tl.store(yk_base + HALF + d_offs[None, :], y2.to(tl.bfloat16), mask=m2d)


class _FusedRoPEQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int):
        if unsqueeze_dim == 1:
            b, hq, s, d = q.shape
            hk = k.shape[1]
            sq_b, sq_h, sq_s = q.stride(0), q.stride(1), q.stride(2)
            sk_b, sk_h, sk_s = k.stride(0), k.stride(1), k.stride(2)
            # Allocate in [B, S, H, D] layout transposed to [B, H, S, D] so FA4 transpose(1,2) is zero-copy contiguous!
            yq = torch.empty((b, s, hq, d), device=q.device, dtype=torch.bfloat16).transpose(1, 2)
            yk = torch.empty((b, s, hk, d), device=k.device, dtype=torch.bfloat16).transpose(1, 2)
            syq_b, syq_h, syq_s = yq.stride(0), yq.stride(1), yq.stride(2)
            syk_b, syk_h, syk_s = yk.stride(0), yk.stride(1), yk.stride(2)
        else:
            b, s, hq, d = q.shape
            hk = k.shape[2]
            sq_b, sq_s, sq_h = q.stride(0), q.stride(1), q.stride(2)
            sk_b, sk_s, sk_h = k.stride(0), k.stride(1), k.stride(2)
            yq = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
            yk = torch.empty(k.shape, device=k.device, dtype=torch.bfloat16)
            syq_b, syq_s, syq_h = yq.stride(0), yq.stride(1), yq.stride(2)
            syk_b, syk_s, syk_h = yk.stride(0), yk.stride(1), yk.stride(2)
        sc_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        sc_s = cos.stride(1)
        half = d // 2
        block_half = triton.next_power_of_2(half)
        _rope_qk_kernel[(b * s,)](
            q, k, cos, sin, yq, yk,
            sq_b, sq_h, sq_s,
            sk_b, sk_h, sk_s,
            sc_b, sc_s,
            syq_b, syq_h, syq_s,
            syk_b, syk_h, syk_s,
            s,
            Hq=hq,
            Hk=hk,
            HALF=half,
            BLOCK_H=8,
            BLOCK_HALF=block_half,
            IS_BWD=False,
            num_warps=4,
        )
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        return yq, yk

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos, sin = ctx.saved_tensors
        unsqueeze_dim = ctx.unsqueeze_dim
        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()
        if unsqueeze_dim == 1:
            b, hq, s, d = dq.shape
            hk = dk.shape[1]
            sq_b, sq_h, sq_s = dq.stride(0), dq.stride(1), dq.stride(2)
            sk_b, sk_h, sk_s = dk.stride(0), dk.stride(1), dk.stride(2)
            gxq = torch.empty((b, s, hq, d), device=dq.device, dtype=torch.bfloat16).transpose(1, 2)
            gxk = torch.empty((b, s, hk, d), device=dk.device, dtype=torch.bfloat16).transpose(1, 2)
            syq_b, syq_h, syq_s = gxq.stride(0), gxq.stride(1), gxq.stride(2)
            syk_b, syk_h, syk_s = gxk.stride(0), gxk.stride(1), gxk.stride(2)
        else:
            b, s, hq, d = dq.shape
            hk = dk.shape[2]
            sq_b, sq_s, sq_h = dq.stride(0), dq.stride(1), dq.stride(2)
            sk_b, sk_s, sk_h = dk.stride(0), dk.stride(1), dk.stride(2)
            gxq = torch.empty(dq.shape, device=dq.device, dtype=torch.bfloat16)
            gxk = torch.empty(dk.shape, device=dk.device, dtype=torch.bfloat16)
            syq_b, syq_s, syq_h = gxq.stride(0), gxq.stride(1), gxq.stride(2)
            syk_b, syk_s, syk_h = gxk.stride(0), gxk.stride(1), gxk.stride(2)
        sc_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        sc_s = cos.stride(1)
        half = d // 2
        block_half = triton.next_power_of_2(half)
        _rope_qk_kernel[(b * s,)](
            dq, dk, cos, sin, gxq, gxk,
            sq_b, sq_h, sq_s,
            sk_b, sk_h, sk_s,
            sc_b, sc_s,
            syq_b, syq_h, syq_s,
            syk_b, syk_h, syk_s,
            s,
            Hq=hq,
            Hk=hk,
            HALF=half,
            BLOCK_H=8,
            BLOCK_HALF=block_half,
            IS_BWD=True,
            num_warps=4,
        )
        return gxq, gxk, None, None, None


_ROPE_PATCHED_MODS: set[str] = set()


def _patch_qwen3_rope() -> None:
    mod_name = "transformers.models.qwen3.modeling_qwen3"
    if mod_name in _ROPE_PATCHED_MODS:
        return
    try:
        import importlib  # noqa: PLC0415

        mod = importlib.import_module(mod_name)
    except Exception:
        return
    orig_fn = getattr(mod, "apply_rotary_pos_emb", None)
    if orig_fn is None:
        return

    def _fused_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1, _orig=orig_fn):
        if (
            q.is_cuda
            and k.is_cuda
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and cos.ndim == 3
            and sin.ndim == 3
            and q.ndim == 4
            and k.ndim == 4
            and unsqueeze_dim in (1, 2)
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and cos.stride(-1) == 1
            and sin.stride(-1) == 1
            and q.shape[-1] % 2 == 0
            and q.shape[-1] <= 256
            and not cos.requires_grad
            and not sin.requires_grad
            and not torch.compiler.is_compiling()
        ):
            return _FusedRoPEQK.apply(q, k, cos, sin, unsqueeze_dim)
        return _orig(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)

    mod.apply_rotary_pos_emb = _fused_apply_rotary_pos_emb
    _ROPE_PATCHED_MODS.add(mod_name)


def patch_muse_glimmer_fusions(model: nn.Module) -> int:
    """Patch Muse-Glimmer RMSNorm and MLP SwiGLU modules with fused Triton kernels."""
    if not FUSE_MUSE_GLIMMER or not torch.cuda.is_available():
        return 0
    patched_types = 0
    for module in model.modules():
        cls = type(module)
        if cls in _PATCHED_CLASSES:
            continue
        name = cls.__name__
        if name == "MuseGlimmerTextCenteredRMSNorm":
            orig_fwd = cls.forward

            def _centered_rmsnorm_fwd(self, x: torch.Tensor, _orig=orig_fwd):
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.shape[-1] <= 8192
                    and not torch.compiler.is_compiling()
                ):
                    return _FusedRMSNorm.apply(x, self.weight, float(self.eps), True)
                return _orig(self, x)

            cls.forward = _centered_rmsnorm_fwd
            _PATCHED_CLASSES.add(cls)
            patched_types += 1
        elif name in ("MuseGlimmerRMSNorm", "Qwen3RMSNorm"):
            orig_fwd = cls.forward

            def _rmsnorm_fwd(self, hidden_states: torch.Tensor, _orig=orig_fwd):
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape[-1] <= 8192
                    and not torch.compiler.is_compiling()
                ):
                    w = self.weight if getattr(self, "with_scale", True) else None
                    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
                    return _FusedRMSNorm.apply(hidden_states, w, eps, False)
                return _orig(self, hidden_states)

            cls.forward = _rmsnorm_fwd
            _PATCHED_CLASSES.add(cls)
            patched_types += 1
            if name == "Qwen3RMSNorm":
                _patch_qwen3_rope()
        elif name in ("MuseGlimmerTextMLP", "Qwen3MLP", "LigerSwiGLUMLP"):
            orig_fwd = cls.forward

            def _mlp_fwd(self, x: torch.Tensor, _orig=orig_fwd):
                if x.is_cuda and x.dtype == torch.bfloat16 and not torch.compiler.is_compiling():
                    fgu = getattr(self, "_halo_fused_gu", None)
                    if fgu is not None and x.numel() > 0:
                        gp, up = self.gate_proj, self.up_proj
                        if (
                            not gp.merged
                            and not up.merged
                            and not gp.disable_adapters
                            and not up.disable_adapters
                            and len(gp.active_adapters) == 1
                            and len(up.active_adapters) == 1
                        ):
                            ag, au = gp.active_adapters[0], up.active_adapters[0]
                            dg, du = gp.lora_dropout[ag], up.lora_dropout[au]
                            drop_g = (
                                0.0
                                if (not gp.training or isinstance(dg, nn.Identity) or getattr(dg, "p", 1.0) == 0.0)
                                else float(dg.p)
                            )
                            drop_u = (
                                0.0
                                if (not up.training or isinstance(du, nn.Identity) or getattr(du, "p", 1.0) == 0.0)
                                else float(du.p)
                            )
                            w_gu_fp8, scale_fwd, scale_bwd = fgu
                            m_rows = x.numel() // x.shape[-1]
                            pad_m = (16 - (m_rows % 16)) % 16
                            x_in = F.pad(x.reshape(m_rows, -1), (0, 0, 0, pad_m)) if pad_m else x
                            act = _FusedGateUpSwiGLU.apply(
                                x_in,
                                w_gu_fp8,
                                scale_fwd,
                                scale_bwd,
                                gp.lora_A[ag].weight,
                                gp.lora_B[ag].weight,
                                float(gp.scaling[ag]),
                                drop_g,
                                up.lora_A[au].weight,
                                up.lora_B[au].weight,
                                float(up.scaling[au]),
                                drop_u,
                            )
                            if pad_m:
                                act = act[:m_rows].view(*x.shape[:-1], -1)
                            return self.down_proj(act)
                    return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))
                return _orig(self, x)

            cls.forward = _mlp_fwd
            _PATCHED_CLASSES.add(cls)
            patched_types += 1

    if patched_types:
        logger.info("Patched %d Muse-Glimmer module classes with fused Triton RMSNorm/SwiGLU", patched_types)
    return patched_types


class _FusedQKV(torch.autograd.Function):
    """Fused q_proj + k_proj + v_proj single-GEMM FP8-fwd + NVFP4-bwd + LoRA (1 fwd GEMM, 1 bwd dx GEMM)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv_fp8: torch.Tensor,
        scale_fwd: torch.Tensor,
        scale_bwd: torch.Tensor,
        q_dim: int,
        k_dim: int,
        v_dim: int,
        la_q: torch.Tensor,
        lb_q: torch.Tensor,
        scale_q: float,
        drop_q: float,
        la_k: torch.Tensor,
        lb_k: torch.Tensor,
        scale_k: float,
        drop_k: float,
        la_v: torch.Tensor,
        lb_v: torch.Tensor,
        scale_v: float,
        drop_v: float,
    ):
        import halo.kernels.frozen_fp8_linear_sm120 as _fp8_mod  # noqa: PLC0415

        orig_shape = x.shape
        h_dim = orig_shape[-1]
        x_2d = x.reshape(-1, h_dim)

        nvfp4_fwd = getattr(w_qkv_fp8, "_halo_nvfp4_fwd", None)
        if nvfp4_fwd is not None:
            from halo.kernels.nvfp4_bwd_sm120 import nvfp4_fwd_mm  # noqa: PLC0415

            w_fwd_q, s_fwd_q, w_inv_f = nvfp4_fwd
            qkv_2d, out_beta = nvfp4_fwd_mm(x_2d, w_fwd_q, s_fwd_q, w_inv_f)
            a_fp8, a_s = (None, None) if _fp8_mod.SAVE_BF16_LORA_ACT else quant_row_fp8(x_2d)
        else:
            a_fp8, a_s = quant_row_fp8(x_2d)
            qkv_2d = torch._scaled_mm(
                a_fp8, w_qkv_fp8.t(), scale_a=a_s.unsqueeze(1), scale_b=scale_fwd, out_dtype=torch.bfloat16
            )
            out_beta = 1.0

        la_q_bf16 = la_q if la_q.dtype == torch.bfloat16 else la_q.to(torch.bfloat16)
        lb_q_bf16 = lb_q if lb_q.dtype == torch.bfloat16 else lb_q.to(torch.bfloat16)
        la_k_bf16 = la_k if la_k.dtype == torch.bfloat16 else la_k.to(torch.bfloat16)
        lb_k_bf16 = lb_k if lb_k.dtype == torch.bfloat16 else lb_k.to(torch.bfloat16)
        la_v_bf16 = la_v if la_v.dtype == torch.bfloat16 else la_v.to(torch.bfloat16)
        lb_v_bf16 = lb_v if lb_v.dtype == torch.bfloat16 else lb_v.to(torch.bfloat16)

        if drop_q > 0.0 and drop_k > 0.0 and drop_v > 0.0:
            xl_q, mask_q, xl_k, mask_k, xl_v, mask_v = bitpack_dropout_triple_fwd(x_2d, drop_q, drop_k, drop_v)
        else:
            empty_u8 = torch.empty(0, device=x.device, dtype=torch.uint8)
            xl_q, mask_q = bitpack_dropout_fwd(x_2d, drop_q) if drop_q > 0.0 else (x_2d, empty_u8)
            xl_k, mask_k = bitpack_dropout_fwd(x_2d, drop_k) if drop_k > 0.0 else (x_2d, empty_u8)
            xl_v, mask_v = bitpack_dropout_fwd(x_2d, drop_v) if drop_v > 0.0 else (x_2d, empty_u8)
        h_q = F.linear(xl_q, la_q_bf16)
        torch.addmm(qkv_2d[:, :q_dim], h_q, lb_q_bf16.t(), beta=out_beta, alpha=scale_q, out=qkv_2d[:, :q_dim])
        h_k = F.linear(xl_k, la_k_bf16)
        torch.addmm(
            qkv_2d[:, q_dim : q_dim + k_dim],
            h_k,
            lb_k_bf16.t(),
            beta=out_beta,
            alpha=scale_k,
            out=qkv_2d[:, q_dim : q_dim + k_dim],
        )
        h_v = F.linear(xl_v, la_v_bf16)
        torch.addmm(
            qkv_2d[:, q_dim + k_dim :],
            h_v,
            lb_v_bf16.t(),
            beta=out_beta,
            alpha=scale_v,
            out=qkv_2d[:, q_dim + k_dim :],
        )

        if _fp8_mod.SAVE_BF16_LORA_ACT:
            ctx.save_for_backward(
                xl_q, xl_k, xl_v,
                mask_q, h_q, mask_k, h_k, mask_v, h_v,
                w_qkv_fp8, scale_fwd, scale_bwd,
                la_q_bf16, lb_q_bf16, la_k_bf16, lb_k_bf16, la_v_bf16, lb_v_bf16,
            )
            ctx.saved_bf16 = True
        else:
            ctx.save_for_backward(
                a_fp8, a_s,
                mask_q, h_q, mask_k, h_k, mask_v, h_v,
                w_qkv_fp8, scale_fwd, scale_bwd,
                la_q_bf16, lb_q_bf16, la_k_bf16, lb_k_bf16, la_v_bf16, lb_v_bf16,
            )
            ctx.saved_bf16 = False

        ctx.orig_shape = orig_shape
        ctx.qkv_dims = (q_dim, k_dim, v_dim)
        ctx.scales = (scale_q, scale_k, scale_v)
        ctx.drops = (drop_q, drop_k, drop_v)
        ctx.dtypes = (la_q.dtype, lb_q.dtype, la_k.dtype, lb_k.dtype, la_v.dtype, lb_v.dtype)

        q = qkv_2d[:, :q_dim].reshape(*orig_shape[:-1], q_dim)
        k = qkv_2d[:, q_dim : q_dim + k_dim].reshape(*orig_shape[:-1], k_dim)
        v = qkv_2d[:, q_dim + k_dim :].reshape(*orig_shape[:-1], v_dim)
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        if ctx.saved_bf16:
            (
                xl_q, xl_k, xl_v,
                mask_q, h_q, mask_k, h_k, mask_v, h_v,
                w_qkv_fp8, scale_fwd, scale_bwd,
                la_q_bf16, lb_q_bf16, la_k_bf16, lb_k_bf16, la_v_bf16, lb_v_bf16,
            ) = ctx.saved_tensors
            a_fp8 = a_s = None
        else:
            (
                a_fp8, a_s,
                mask_q, h_q, mask_k, h_k, mask_v, h_v,
                w_qkv_fp8, scale_fwd, scale_bwd,
                la_q_bf16, lb_q_bf16, la_k_bf16, lb_k_bf16, la_v_bf16, lb_v_bf16,
            ) = ctx.saved_tensors
            xl_q = xl_k = xl_v = None

        q_dim, k_dim, v_dim = ctx.qkv_dims
        scale_q, scale_k, scale_v = ctx.scales
        drop_q, drop_k, drop_v = ctx.drops
        dt_laq, dt_lbq, dt_lak, dt_lbk, dt_lav, dt_lbv = ctx.dtypes
        orig_shape = ctx.orig_shape

        dq_2d = dq.reshape(-1, q_dim)
        dk_2d = dk.reshape(-1, k_dim)
        dv_2d = dv.reshape(-1, v_dim)
        dqkv_2d = torch.cat([dq_2d, dk_2d, dv_2d], dim=-1)

        xl_shared = (
            dequant_row_fp8_bf16(a_fp8, a_s)
            if (xl_q is None and (drop_q == 0.0 or drop_k == 0.0 or drop_v == 0.0))
            else None
        )

        def _lora_grads(dy_2d, h_2d, xl_2d, mask, drop_p, lb_bf16, scale, need_a, need_b, dt_a, dt_b):
            d_lb = None
            if need_b:
                d_lb = torch.mm(dy_2d.t(), h_2d)
                if scale != 1.0:
                    d_lb.mul_(scale)
                if d_lb.dtype != dt_b:
                    d_lb = d_lb.to(dt_b)
            dh = torch.mm(dy_2d, lb_bf16)
            if scale != 1.0:
                dh.mul_(scale)
            d_la = None
            if need_a:
                if xl_2d is None:
                    xl_2d = (
                        dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, mask, drop_p)
                        if drop_p > 0.0
                        else xl_shared
                    )
                d_la = torch.mm(dh.t(), xl_2d)
                if d_la.dtype != dt_a:
                    d_la = d_la.to(dt_a)
            return dh, d_la, d_lb

        dh_q, d_la_q, d_lb_q = _lora_grads(
            dq_2d, h_q, xl_q, mask_q, drop_q, lb_q_bf16, scale_q,
            ctx.needs_input_grad[7], ctx.needs_input_grad[8], dt_laq, dt_lbq,
        )
        dh_k, d_la_k, d_lb_k = _lora_grads(
            dk_2d, h_k, xl_k, mask_k, drop_k, lb_k_bf16, scale_k,
            ctx.needs_input_grad[11], ctx.needs_input_grad[12], dt_lak, dt_lbk,
        )
        dh_v, d_la_v, d_lb_v = _lora_grads(
            dv_2d, h_v, xl_v, mask_v, drop_v, lb_v_bf16, scale_v,
            ctx.needs_input_grad[15], ctx.needs_input_grad[16], dt_lav, dt_lbv,
        )

        dx = None
        if ctx.needs_input_grad[0]:
            nvfp4_bwd = getattr(w_qkv_fp8, "_halo_nvfp4_bwd", None)
            if nvfp4_bwd is not None:
                from halo.kernels.nvfp4_bwd_sm120 import nvfp4_bwd_dx  # noqa: PLC0415

                w_bwd_q, s_bwd, w_inv_boost, amax_cache = nvfp4_bwd
                dx_2d, dx_scale = nvfp4_bwd_dx(dqkv_2d, w_bwd_q, s_bwd, w_inv_boost, amax_cache=amax_cache)
                if drop_q > 0.0 and drop_k > 0.0 and drop_v > 0.0:
                    add_bitpack_dropout_triple_bwd_inplace(
                        dx_2d,
                        torch.mm(dh_q, la_q_bf16), mask_q, drop_q,
                        torch.mm(dh_k, la_k_bf16), mask_k, drop_k,
                        torch.mm(dh_v, la_v_bf16), mask_v, drop_v,
                        dx_scale=dx_scale,
                    )
                else:
                    dx_2d.mul_(dx_scale.unsqueeze(1).to(torch.bfloat16))
                    for dh_i, la_i, mask_i, drop_i in (
                        (dh_q, la_q_bf16, mask_q, drop_q),
                        (dh_k, la_k_bf16, mask_k, drop_k),
                        (dh_v, la_v_bf16, mask_v, drop_v),
                    ):
                        if drop_i > 0.0:
                            add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_i, la_i), mask_i, drop_i)
                        else:
                            torch.addmm(dx_2d, dh_i, la_i, beta=1.0, alpha=1.0, out=dx_2d)
            else:
                dqkv_fp8, dqkv_s = quant_row_fp8_scaled(dqkv_2d, scale_fwd.squeeze(0))
                w_t_rm = transpose_fp8_contiguous(w_qkv_fp8)
                dx_2d = torch._scaled_mm(
                    dqkv_fp8, w_t_rm.t(), scale_a=dqkv_s.unsqueeze(1), scale_b=scale_bwd, out_dtype=torch.bfloat16
                )
                if drop_q > 0.0 and drop_k > 0.0 and drop_v > 0.0:
                    add_bitpack_dropout_triple_bwd_inplace(
                        dx_2d,
                        torch.mm(dh_q, la_q_bf16), mask_q, drop_q,
                        torch.mm(dh_k, la_k_bf16), mask_k, drop_k,
                        torch.mm(dh_v, la_v_bf16), mask_v, drop_v,
                    )
                else:
                    for dh_i, la_i, mask_i, drop_i in (
                        (dh_q, la_q_bf16, mask_q, drop_q),
                        (dh_k, la_k_bf16, mask_k, drop_k),
                        (dh_v, la_v_bf16, mask_v, drop_v),
                    ):
                        if drop_i > 0.0:
                            add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_i, la_i), mask_i, drop_i)
                        else:
                            torch.addmm(dx_2d, dh_i, la_i, beta=1.0, alpha=1.0, out=dx_2d)
            dx = dx_2d.reshape(*orig_shape)

        return (
            dx, None, None, None, None, None, None,
            d_la_q, d_lb_q, None, None,
            d_la_k, d_lb_k, None, None,
            d_la_v, d_lb_v, None, None,
        )


def fuse_qwen3_qkv_fp8(model: nn.Module) -> int:
    """Fuse Qwen3Attention q_proj + k_proj + v_proj into a single [Q+K+V, H] per-row FP8 + NVFP4-bwd GEMM."""
    if not FUSE_MUSE_GLIMMER or not torch.cuda.is_available():
        return 0
    fused = 0
    for module in model.modules():
        if type(module).__name__ != "Qwen3Attention":
            continue
        qp = getattr(module, "q_proj", None)
        kp = getattr(module, "k_proj", None)
        vp = getattr(module, "v_proj", None)
        if not all(p is not None and hasattr(p, "base_layer") for p in (qp, kp, vp)):
            continue
        qb, kb, vb = qp.base_layer, kp.base_layer, vp.base_layer
        if not all(isinstance(b, nn.Linear) and b.bias is None for b in (qb, kb, vb)):
            continue
        wq, wk, wv = qb.weight, kb.weight, vb.weight
        if any(
            w is None or w.requires_grad or w.dtype != torch.bfloat16 or not w.is_cuda
            or torch.cuda.get_device_capability(w.device)[0] < 9
            for w in (wq, wk, wv)
        ):
            continue
        q_dim, h_dim = wq.shape
        k_dim, hk = wk.shape
        v_dim, hv = wv.shape
        if hk != h_dim or hv != h_dim or any(d % 16 != 0 for d in (q_dim, k_dim, v_dim, h_dim)):
            continue
        with torch.no_grad():
            from halo.kernels.nvfp4_bwd_sm120 import pack_weight_bwd_nvfp4  # noqa: PLC0415

            w_cat = torch.cat([wq.data, wk.data, wv.data], dim=0)
            nvfp4_bwd = pack_weight_bwd_nvfp4(w_cat)
            nvfp4_fwd = None
            scale_row = (w_cat.abs().amax(dim=1).float() / 448.0).clamp_min(1e-12)
            w_qkv_fp8 = (w_cat.float() / scale_row[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            if nvfp4_fwd is not None:
                w_qkv_fp8._halo_nvfp4_fwd = nvfp4_fwd
            if nvfp4_bwd is not None:
                w_qkv_fp8._halo_nvfp4_bwd = (*nvfp4_bwd, [None])
            else:
                import halo.kernels.frozen_fp8_linear_sm120 as _fp8_mod  # noqa: PLC0415

                if _fp8_mod.CACHE_FP8_TRANSPOSE:
                    w_qkv_fp8._halo_w_t_rm = transpose_fp8_contiguous(w_qkv_fp8)
            scale_fwd = scale_row.view(1, q_dim + k_dim + v_dim).contiguous()
            scale_bwd = torch.ones((1, h_dim), device=wq.device, dtype=torch.float32)
            del w_cat
            wq.data = torch.empty(0, device=wq.device, dtype=torch.float8_e4m3fn)
            wk.data = torch.empty(0, device=wk.device, dtype=torch.float8_e4m3fn)
            wv.data = torch.empty(0, device=wv.device, dtype=torch.float8_e4m3fn)

        cache: list = [None, None, None]  # [input_ref, k_tensor, v_tensor]

        def _make_q_fwd(
            _qp=qp, _kp=kp, _vp=vp, _w=w_qkv_fp8, _sf=scale_fwd, _sb=scale_bwd,
            _qd=q_dim, _kd=k_dim, _vd=v_dim, _cache=cache,
        ):
            def _q_fwd(x: torch.Tensor) -> torch.Tensor:
                aq, ak, av = _qp.active_adapters[0], _kp.active_adapters[0], _vp.active_adapters[0]
                dq_m, dk_m, dv_m = _qp.lora_dropout[aq], _kp.lora_dropout[ak], _vp.lora_dropout[av]
                drop_q = 0.0 if (not _qp.training or isinstance(dq_m, nn.Identity) or getattr(dq_m, "p", 1.0) == 0.0) else float(dq_m.p)
                drop_k = 0.0 if (not _kp.training or isinstance(dk_m, nn.Identity) or getattr(dk_m, "p", 1.0) == 0.0) else float(dk_m.p)
                drop_v = 0.0 if (not _vp.training or isinstance(dv_m, nn.Identity) or getattr(dv_m, "p", 1.0) == 0.0) else float(dv_m.p)
                m_rows = x.numel() // x.shape[-1]
                pad_m = (16 - (m_rows % 16)) % 16
                x_in = F.pad(x.reshape(m_rows, -1), (0, 0, 0, pad_m)) if pad_m else x
                q, k, v = _FusedQKV.apply(
                    x_in, _w, _sf, _sb, _qd, _kd, _vd,
                    _qp.lora_A[aq].weight, _qp.lora_B[aq].weight, float(_qp.scaling[aq]), drop_q,
                    _kp.lora_A[ak].weight, _kp.lora_B[ak].weight, float(_kp.scaling[ak]), drop_k,
                    _vp.lora_A[av].weight, _vp.lora_B[av].weight, float(_vp.scaling[av]), drop_v,
                )
                if pad_m:
                    q = q[:m_rows].view(*x.shape[:-1], _qd)
                    k = k[:m_rows].view(*x.shape[:-1], _kd)
                    v = v[:m_rows].view(*x.shape[:-1], _vd)
                _cache[0] = x
                _cache[1] = k
                _cache[2] = v
                return q

            return _q_fwd

        def _make_k_fwd(_cache=cache):
            def _k_fwd(x: torch.Tensor) -> torch.Tensor:
                k = _cache[1]
                _cache[1] = None
                return k

            return _k_fwd

        def _make_v_fwd(_cache=cache):
            def _v_fwd(x: torch.Tensor) -> torch.Tensor:
                v = _cache[2]
                _cache[0] = None
                _cache[2] = None
                return v

            return _v_fwd

        qp.forward = _make_q_fwd()
        kp.forward = _make_k_fwd()
        vp.forward = _make_v_fwd()
        fused += 1
    if fused:
        torch.cuda.empty_cache()
        logger.info("Fused %d Qwen3Attention q/k/v triples into single [Q+K+V, H] per-row FP8 + NVFP4-bwd weights", fused)
    return fused
