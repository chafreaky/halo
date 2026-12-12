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
    bitpack_dropout_fwd,
    dequant_fp8_bitpack_masked_bf16,
    dequant_row_fp8_bf16,
    quant_row_fp8,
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
        num_warps = 2 if block_d <= 256 else (4 if block_d <= 2048 else 8)
        has_weight = weight is not None
        w_arg = weight if has_weight else x_2d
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
        ctx.save_for_backward(x_2d, rstd, weight if has_weight else torch.empty(0, device=x.device))
        ctx.has_weight = has_weight
        ctx.centered = centered
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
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
            num_warps = 2 if block_d <= 256 else (4 if block_d <= 2048 else 8)
            w_arg = weight if ctx.has_weight else dy_2d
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

        a_fp8, a_s = quant_row_fp8(x_2d)
        gu_2d = torch._scaled_mm(
            a_fp8, w_gu_fp8.t(), scale_a=a_s.unsqueeze(1), scale_b=scale_fwd, out_dtype=torch.bfloat16
        )

        la_g_bf16 = la_g if la_g.dtype == torch.bfloat16 else la_g.to(torch.bfloat16)
        lb_g_bf16 = lb_g if lb_g.dtype == torch.bfloat16 else lb_g.to(torch.bfloat16)
        la_u_bf16 = la_u if la_u.dtype == torch.bfloat16 else la_u.to(torch.bfloat16)
        lb_u_bf16 = lb_u if lb_u.dtype == torch.bfloat16 else lb_u.to(torch.bfloat16)

        if drop_g > 0.0:
            xl_g, mask_g = bitpack_dropout_fwd(x_2d, drop_g)
        else:
            xl_g = x_2d
            mask_g = torch.empty(0, device=x.device, dtype=torch.uint8)
        h_g = F.linear(xl_g, la_g_bf16)
        torch.addmm(gu_2d[:, :i_dim], h_g, lb_g_bf16.t(), beta=1.0, alpha=scale_g, out=gu_2d[:, :i_dim])

        if drop_u > 0.0:
            xl_u, mask_u = bitpack_dropout_fwd(x_2d, drop_u)
        else:
            xl_u = x_2d
            mask_u = torch.empty(0, device=x.device, dtype=torch.uint8)
        h_u = F.linear(xl_u, la_u_bf16)
        torch.addmm(gu_2d[:, i_dim:], h_u, lb_u_bf16.t(), beta=1.0, alpha=scale_u, out=gu_2d[:, i_dim:])

        out_2d = torch.empty((m, i_dim), device=x.device, dtype=torch.bfloat16)
        block = 1024
        _swiglu_fwd_2d_kernel[(m, triton.cdiv(i_dim, block))](
            gu_2d, out_2d, gu_2d.stride(0), out_2d.stride(0), I=i_dim, BLOCK=block, num_warps=4
        )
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
            scale_bwd,
            la_g_bf16,
            lb_g_bf16,
            la_u_bf16,
            lb_u_bf16,
        )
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
            scale_bwd,
            la_g_bf16,
            lb_g_bf16,
            la_u_bf16,
            lb_u_bf16,
        ) = ctx.saved_tensors
        i_dim = ctx.i_dim
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, i_dim)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        m = dy_2d.shape[0]

        d_gu_2d = torch.empty((m, 2 * i_dim), device=dy_2d.device, dtype=torch.bfloat16)
        block = 1024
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
        d_la_g = None
        if ctx.needs_input_grad[4]:
            xl_g = (
                dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, mask_g, ctx.drop_g)
                if ctx.drop_g > 0.0
                else dequant_row_fp8_bf16(a_fp8, a_s)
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
            xl_u = (
                dequant_fp8_bitpack_masked_bf16(a_fp8, a_s, mask_u, ctx.drop_u)
                if ctx.drop_u > 0.0
                else dequant_row_fp8_bf16(a_fp8, a_s)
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
                        dx_2d.mul_(dx_scale.to(torch.bfloat16))
                        torch.addmm(dx_2d, dh_g, la_g_bf16, beta=1.0, alpha=1.0, out=dx_2d)
                    if ctx.drop_u > 0.0:
                        add_bitpack_dropout_bwd_inplace(dx_2d, torch.mm(dh_u, la_u_bf16), mask_u, ctx.drop_u)
                    else:
                        torch.addmm(dx_2d, dh_u, la_u_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            else:
                d_gu_fp8, d_gu_s = quant_row_fp8(d_gu_2d)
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
    for module in model.modules():
        if type(module).__name__ != "MuseGlimmerTextMLP":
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
        with torch.no_grad():
            from halo.kernels.nvfp4_bwd_sm120 import pack_weight_bwd_nvfp4  # noqa: PLC0415

            w_cat = torch.cat([wg.data, wu.data], dim=0)
            nvfp4_bwd = pack_weight_bwd_nvfp4(w_cat)
            scale_s = (w_cat.abs().amax().float() / 448.0).clamp_min(1e-12)
            w_gu_fp8 = (w_cat.float() / scale_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            if nvfp4_bwd is not None:
                w_gu_fp8._halo_nvfp4_bwd = (*nvfp4_bwd, [None])
            scale_fwd = scale_s.expand(1, 2 * i_dim).contiguous()
            scale_bwd = scale_s.expand(1, h_dim).contiguous()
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
        elif name == "MuseGlimmerRMSNorm":
            orig_fwd = cls.forward

            def _rmsnorm_fwd(self, hidden_states: torch.Tensor, _orig=orig_fwd):
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.shape[-1] <= 8192
                    and not torch.compiler.is_compiling()
                ):
                    w = self.weight if getattr(self, "with_scale", True) else None
                    return _FusedRMSNorm.apply(hidden_states, w, float(self.eps), False)
                return _orig(self, hidden_states)

            cls.forward = _rmsnorm_fwd
            _PATCHED_CLASSES.add(cls)
            patched_types += 1
        elif name == "MuseGlimmerTextMLP":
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
