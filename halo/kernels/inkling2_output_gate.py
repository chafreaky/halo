"""Fuse Inkling 2 Loop's bf16 sigmoid gate and attention-output multiply."""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

from triton.language.extra import libdevice

from halo.env import env_flag

FUSE_OUTPUT_GATE = env_flag("HALO_INKLING_OUTPUT_GATE", True)


@triton.jit(do_not_specialize=["n"])
def _output_gate_forward(logits, attention, sigmoid_table, output, gate_q_ptr, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    bits = tl.load(logits + index, mask, other=0.0).to(tl.uint16, bitcast=True)
    gate = tl.load(sigmoid_table + bits.to(tl.int32)).to(tl.float32)
    value = tl.load(attention + index, mask, other=0.0).to(tl.float32)
    tl.store(output + index, (value * gate).to(output.dtype.element_ty), mask)
    tl.store(gate_q_ptr + index, libdevice.rint(gate * 255.0).to(tl.uint8), mask)


@triton.jit(do_not_specialize=["n"])
def _output_gate_backward(
    gate_q_ptr, attention, grad_output, grad_logits, grad_attention, n, BLOCK: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    gate = tl.load(gate_q_ptr + index, mask, other=0).to(tl.float32) * (1.0 / 255.0)
    value = tl.load(attention + index, mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_output + index, mask, other=0.0).to(tl.float32)
    sigmoid_grad = ((grad * value) * (1.0 - gate)) * gate
    tl.store(grad_logits + index, sigmoid_grad.to(grad_logits.dtype.element_ty), mask)
    tl.store(grad_attention + index, (grad * gate).to(grad_attention.dtype.element_ty), mask)


@functools.lru_cache(maxsize=16)
def _report_gate_shape(shape):
    logging.getLogger(__name__).info("Using fused Inkling output gate at shape %s", shape)


class _OutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention: torch.Tensor, logits: torch.Tensor, sigmoid_table: torch.Tensor) -> torch.Tensor:
        _report_gate_shape(tuple(attention.shape))
        output = torch.empty_like(attention)
        gate_q = torch.empty(logits.shape, device=logits.device, dtype=torch.uint8)
        _output_gate_forward[(triton.cdiv(attention.numel(), 1024),)](
            logits, attention, sigmoid_table, output, gate_q, attention.numel(), BLOCK=1024, enable_fp_fusion=False
        )
        ctx.save_for_backward(attention, gate_q)
        ctx.logits_dtype = logits.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        attention, gate_q = ctx.saved_tensors
        if torch.is_grad_enabled():
            gate = gate_q.float() * (1.0 / 255.0)
            grad = grad_output.float()
            sigmoid_grad = ((grad * attention.float()) * (1.0 - gate)) * gate
            return (grad * gate).to(attention.dtype), sigmoid_grad.to(ctx.logits_dtype), None

        grad_attention = torch.empty_like(attention)
        grad_logits = torch.empty(gate_q.shape, device=gate_q.device, dtype=ctx.logits_dtype)
        _output_gate_backward[(triton.cdiv(attention.numel(), 1024),)](
            gate_q,
            attention,
            grad_output.contiguous(),
            grad_logits,
            grad_attention,
            attention.numel(),
            BLOCK=1024,
            enable_fp_fusion=False,
        )
        return grad_attention, grad_logits, None


def _eager_output_gate(attention: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return (attention.float() * torch.sigmoid(logits.float())).to(attention.dtype)


def inkling2_loop_output_gate(
    attention: torch.Tensor, logits: torch.Tensor, sigmoid_table: torch.Tensor | None = None
) -> torch.Tensor:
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
        or type(sigmoid_table) is not torch.Tensor
        or sigmoid_table.device != attention.device
        or sigmoid_table.dtype != torch.float32
        or sigmoid_table.shape != (65536,)
        or not sigmoid_table.is_contiguous()
        or torch.is_inference(sigmoid_table)
    ):
        return _eager_output_gate(attention, logits)
    return _OutputGate.apply(attention, logits, sigmoid_table)


def warm_inkling2_loop_output_gate(device: torch.device) -> torch.Tensor | None:
    """Build the exact bf16-input sigmoid table and warm both gate directions on the current stream."""
    if device.type != "cuda":
        return None
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.uint16)
        sigmoid_table = torch.sigmoid(bits.view(torch.bfloat16).float()).detach()
        attention = torch.zeros((1, 17, 3072), device=device, dtype=torch.bfloat16, requires_grad=True)
        logits = torch.zeros_like(attention, requires_grad=True)
        inkling2_loop_output_gate(attention, logits, sigmoid_table).sum().backward()
        torch.cuda.current_stream(device).synchronize()
    return sigmoid_table
