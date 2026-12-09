"""Fused Triton kernels for Muse-Glimmer-30B (CenteredRMSNorm, RMSNorm, SwiGLU).

Replaces eager PyTorch FP32-cast RMSNorm and SwiGLU ops with single-pass Triton
kernels that keep exact FP32 internal math while saving only BF16 inputs and
FP32 rstd (cutting activation memory by ~700 MiB/layer at 4096x1).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.env import env_flag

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
                    return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))
                return _orig(self, x)

            cls.forward = _mlp_fwd
            _PATCHED_CLASSES.add(cls)
            patched_types += 1

    if patched_types:
        logger.info("Patched %d Muse-Glimmer module classes with fused Triton RMSNorm/SwiGLU", patched_types)
    return patched_types
