"""Fuse Inkling 2 Loop's bf16 sigmoid gate and attention-output multiply."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSE_OUTPUT_GATE = env_flag("HALO_INKLING_OUTPUT_GATE")


@triton.jit(do_not_specialize=["n"])
def _output_gate_forward(logits, attention, output, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    gate = tl.sigmoid(tl.load(logits + index, mask, other=0.0).to(tl.float32))
    value = tl.load(attention + index, mask, other=0.0).to(tl.float32)
    tl.store(output + index, (gate * value).to(output.dtype.element_ty), mask)


@triton.jit(do_not_specialize=["n"])
def _output_gate_backward(logits, attention, grad_output, grad_logits, grad_attention, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    gate = tl.sigmoid(tl.load(logits + index, mask, other=0.0).to(tl.float32))
    value = tl.load(attention + index, mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_output + index, mask, other=0.0).to(tl.float32)
    tl.store(grad_logits + index, (grad * value * gate * (1.0 - gate)).to(grad_logits.dtype.element_ty), mask)
    tl.store(grad_attention + index, (grad * gate).to(grad_attention.dtype.element_ty), mask)


class _OutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        output = torch.empty_like(attention)
        _output_gate_forward[(triton.cdiv(attention.numel(), 256),)](
            logits, attention, output, attention.numel(), BLOCK=256, enable_fp_fusion=False
        )
        ctx.save_for_backward(attention, logits)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        attention, logits = ctx.saved_tensors
        if torch.is_grad_enabled():
            gate = torch.sigmoid(logits.float())
            grad = grad_output.float()
            return (grad * gate).to(attention.dtype), (grad * attention.float() * gate * (1.0 - gate)).to(logits.dtype)

        grad_attention = torch.empty_like(attention)
        grad_logits = torch.empty_like(logits)
        _output_gate_backward[(triton.cdiv(attention.numel(), 256),)](
            logits,
            attention,
            grad_output.contiguous(),
            grad_logits,
            grad_attention,
            attention.numel(),
            BLOCK=256,
            enable_fp_fusion=False,
        )
        return grad_attention, grad_logits


def _eager_output_gate(attention: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return (attention.float() * torch.sigmoid(logits.float())).to(attention.dtype)


def inkling2_loop_output_gate(attention: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Compute ``(attention.float() * sigmoid(logits.float())).to(attention.dtype)`` on supported CUDA rows."""
    if (
        not FUSE_OUTPUT_GATE
        or torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
        or type(attention) is not torch.Tensor
        or type(logits) is not torch.Tensor
        or attention.device.type != "cuda"
        or logits.device != attention.device
        or attention.dtype != torch.bfloat16
        or logits.dtype != torch.bfloat16
        or attention.shape != logits.shape
        or attention.ndim not in (2, 3)
        or not attention.numel()
        or not attention.is_contiguous()
        or not logits.is_contiguous()
        or torch.is_inference(attention)
        or torch.is_inference(logits)
    ):
        return _eager_output_gate(attention, logits)
    return _OutputGate.apply(attention, logits)


def warm_inkling2_loop_output_gate(device: torch.device) -> None:
    """Compile forward and first-order backward for the bf16 gate at model load."""
    if device.type != "cuda":
        return
    attention = torch.zeros((1, 17, 3072), device=device, dtype=torch.bfloat16, requires_grad=True)
    logits = torch.zeros_like(attention, requires_grad=True)
    inkling2_loop_output_gate(attention, logits).sum().backward()
