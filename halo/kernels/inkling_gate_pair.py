"""Fused unweighted/weighted RMSNorm + BF16 pair packing for Inkling 2 Loop's message gates.

Replaces ``pack_gate_pair(self.norm(hidden), self.norm(message), bf16)`` (two FP32
FusedRmsNorm calls + one pack kernel + two 90 MiB saved FP32 inputs) with a single
Triton forward and a single Triton backward reading BF16 gradients directly.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

STAGE_GATE_PAIR = env_flag("HALO_INKLING_GATE_PAIR", True)


@triton.jit
def _pack_pair_kernel(Left, Right, Out, N, Width, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    dst = i + (i // Width) * Width
    tl.store(Out + dst, tl.load(Left + i, mask, other=0.0), mask)
    tl.store(Out + dst + Width, tl.load(Right + i, mask, other=0.0), mask)


@triton.jit(do_not_specialize=["rows", "l_row_stride", "l_batch_stride", "r_row_stride", "r_batch_stride", "rows_per_batch"])
def _norm_pack_pair_fwd(
    Left_ptr,
    Right_ptr,
    Weight_ptr,
    Out_ptr,
    InvRmsL_ptr,
    InvRmsR_ptr,
    rows,
    l_row_stride,
    l_batch_stride,
    r_row_stride,
    r_batch_stride,
    rows_per_batch,
    eps,
    HAS_WEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // rows_per_batch
    seq = row % rows_per_batch
    cols = tl.arange(0, BLOCK_H)
    mask = cols < WIDTH
    l_base = batch * l_batch_stride + seq * l_row_stride + cols
    r_base = batch * r_batch_stride + seq * r_row_stride + cols

    left = tl.load(Left_ptr + l_base, mask=mask, other=0.0).to(tl.float32)
    right = tl.load(Right_ptr + r_base, mask=mask, other=0.0).to(tl.float32)

    inv_l = tl.rsqrt(tl.sum(left * left, 0) / WIDTH + eps)
    inv_r = tl.rsqrt(tl.sum(right * right, 0) / WIDTH + eps)

    out_l = left * inv_l
    out_r = right * inv_r
    if HAS_WEIGHT:
        w = tl.load(Weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        out_l = out_l * w
        out_r = out_r * w

    out_base = row * (2 * WIDTH) + cols
    tl.store(Out_ptr + out_base, out_l.to(Out_ptr.dtype.element_ty), mask=mask)
    tl.store(Out_ptr + out_base + WIDTH, out_r.to(Out_ptr.dtype.element_ty), mask=mask)
    tl.store(InvRmsL_ptr + row, inv_l)
    tl.store(InvRmsR_ptr + row, inv_r)


@triton.jit(do_not_specialize=["rows", "l_row_stride", "l_batch_stride", "r_row_stride", "r_batch_stride", "rows_per_batch"])
def _norm_pack_pair_bwd(
    Left_ptr,
    Right_ptr,
    Weight_ptr,
    InvRmsL_ptr,
    InvRmsR_ptr,
    GradOut_ptr,
    GradLeft_ptr,
    GradRight_ptr,
    rows,
    l_row_stride,
    l_batch_stride,
    r_row_stride,
    r_batch_stride,
    rows_per_batch,
    HAS_WEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEEDS_LEFT: tl.constexpr,
    NEEDS_RIGHT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // rows_per_batch
    seq = row % rows_per_batch
    cols = tl.arange(0, BLOCK_H)
    mask = cols < WIDTH
    l_base = batch * l_batch_stride + seq * l_row_stride + cols
    r_base = batch * r_batch_stride + seq * r_row_stride + cols
    out_base = row * WIDTH + cols
    grad_base = row * (2 * WIDTH) + cols

    if HAS_WEIGHT:
        w = tl.load(Weight_ptr + cols, mask=mask, other=1.0).to(tl.float32)

    if NEEDS_LEFT:
        left = tl.load(Left_ptr + l_base, mask=mask, other=0.0).to(tl.float32)
        inv_l = tl.load(InvRmsL_ptr + row)
        dy_l = tl.load(GradOut_ptr + grad_base, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            dy_l = dy_l * w
        norm_l = left * inv_l
        proj_l = tl.sum(dy_l * norm_l, 0) / WIDTH
        dx_l = inv_l * (dy_l - norm_l * proj_l)
        tl.store(GradLeft_ptr + out_base, dx_l.to(GradLeft_ptr.dtype.element_ty), mask=mask)

    if NEEDS_RIGHT:
        right = tl.load(Right_ptr + r_base, mask=mask, other=0.0).to(tl.float32)
        inv_r = tl.load(InvRmsR_ptr + row)
        dy_r = tl.load(GradOut_ptr + grad_base + WIDTH, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            dy_r = dy_r * w
        norm_r = right * inv_r
        proj_r = tl.sum(dy_r * norm_r, 0) / WIDTH
        dx_r = inv_r * (dy_r - norm_r * proj_r)
        tl.store(GradRight_ptr + out_base, dx_r.to(GradRight_ptr.dtype.element_ty), mask=mask)


class _PackPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right):
        ctx.width = left.shape[-1]
        out = left.new_empty((*left.shape[:-1], 2 * ctx.width), dtype=torch.bfloat16)
        with torch.cuda.device(left.device):
            _pack_pair_kernel[(triton.cdiv(left.numel(), 256),)](left, right, out, left.numel(), ctx.width, BLOCK=256)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.float().split(ctx.width, dim=-1)


class _NormPackPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left: torch.Tensor, right: torch.Tensor, weight: torch.Tensor | None, eps: float):
        width = left.shape[-1]
        rows = left.numel() // width
        rows_per_batch = left.shape[1]
        out = left.new_empty((*left.shape[:-1], 2 * width), dtype=torch.bfloat16)
        inv_l = torch.empty((rows,), device=left.device, dtype=torch.float32)
        inv_r = torch.empty((rows,), device=left.device, dtype=torch.float32)
        has_weight = weight is not None
        w_t = weight.contiguous() if has_weight else left
        block_h = triton.next_power_of_2(width)
        with torch.cuda.device(left.device):
            _norm_pack_pair_fwd[(rows,)](
                left,
                right,
                w_t,
                out,
                inv_l,
                inv_r,
                rows,
                left.stride(1),
                left.stride(0),
                right.stride(1),
                right.stride(0),
                rows_per_batch,
                float(eps),
                HAS_WEIGHT=has_weight,
                WIDTH=width,
                BLOCK_H=block_h,
                num_warps=8,
            )
        ctx.save_for_backward(left, right, weight if has_weight else None, inv_l, inv_r)
        ctx.width = width
        ctx.has_weight = has_weight
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        left, right, weight, inv_l, inv_r = ctx.saved_tensors
        needs_l, needs_r = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_l or needs_r):
            return None, None, None, None
        grad_out = grad_out.contiguous()
        width = ctx.width
        rows = left.numel() // width
        rows_per_batch = left.shape[1]
        dx_l = torch.empty(left.shape, device=left.device, dtype=left.dtype) if needs_l else left
        dx_r = torch.empty(right.shape, device=right.device, dtype=right.dtype) if needs_r else right
        w_t = weight if ctx.has_weight else left
        block_h = triton.next_power_of_2(width)
        with torch.cuda.device(left.device):
            _norm_pack_pair_bwd[(rows,)](
                left,
                right,
                w_t,
                inv_l,
                inv_r,
                grad_out,
                dx_l,
                dx_r,
                rows,
                left.stride(1),
                left.stride(0),
                right.stride(1),
                right.stride(0),
                rows_per_batch,
                HAS_WEIGHT=ctx.has_weight,
                WIDTH=width,
                BLOCK_H=block_h,
                NEEDS_LEFT=needs_l,
                NEEDS_RIGHT=needs_r,
                num_warps=8,
            )
        return dx_l if needs_l else None, dx_r if needs_r else None, None, None


def pack_gate_pair(left, right, dtype):
    if (
        not STAGE_GATE_PAIR
        or torch.compiler.is_compiling()
        or type(left) is not torch.Tensor
        or type(right) is not torch.Tensor
        or not left.is_cuda
        or left.device != right.device
        or left.dtype not in (torch.float32, torch.bfloat16)
        or right.dtype not in (torch.float32, torch.bfloat16)
        or dtype != torch.bfloat16
        or left.ndim != 3
        or not left.numel()
        or left.shape != right.shape
        or left.stride(-1) != 1
        or right.stride(-1) != 1
        or torch.is_inference_mode_enabled()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
    ):
        return torch.cat([left, right], dim=-1).to(dtype)
    return _PackPair.apply(left, right)


def fused_norm_pack_pair(
    left: torch.Tensor,
    right: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    weight: torch.Tensor | None = None,
):
    if (
        not STAGE_GATE_PAIR
        or torch.compiler.is_compiling()
        or type(left) is not torch.Tensor
        or type(right) is not torch.Tensor
        or not left.is_cuda
        or left.device != right.device
        or left.dtype not in (torch.float32, torch.bfloat16)
        or right.dtype not in (torch.float32, torch.bfloat16)
        or dtype != torch.bfloat16
        or left.ndim != 3
        or not left.numel()
        or left.shape != right.shape
        or left.stride(-1) != 1
        or right.stride(-1) != 1
        or (weight is not None and (weight.requires_grad or not weight.is_cuda or weight.shape != (left.shape[-1],)))
        or torch.is_inference_mode_enabled()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
    ):
        return None
    return _NormPackPair.apply(left, right, weight, float(eps))
