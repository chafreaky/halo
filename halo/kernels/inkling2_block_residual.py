"""Experimental fused Inkling block residual for the single-query, frozen-query path.

This is intentionally kept behind an opt-in caller and has a reference fallback in the
model patch. It supports independent fp16/bf16/fp32 state dtypes by promoting each load
before unweighted RMS normalization, query scoring, streaming softmax, and weighted read.
Its backward recomputes scores and writes the two input gradients. CUDA autocast remains
on the reference path because it changes the eager matmul dtypes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _block_residual_fwd(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    n_rows,
    n_blocks,
    hidden,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    query = tl.load(query_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # Online softmax over the small block axis. No normalized stack, logits, or weights
    # are materialized; each source row is loaded and consumed exactly once per query.
    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.zeros((), tl.float32)
    numerator = tl.zeros((BLOCK_H,), tl.float32)
    for state in range(n_blocks + 1):
        if state < n_blocks:
            ptr = blocks_ptr + row * n_blocks * hidden + state * hidden + cols
        else:
            ptr = partial_ptr + row * hidden + cols
        values = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / hidden + eps)
        normalized = values * inverse_rms
        score = tl.sum(normalized * query, 0) * scale

        next_maximum = tl.maximum(maximum, score)
        old_scale = tl.exp(maximum - next_maximum)
        new_scale = tl.exp(score - next_maximum)
        numerator = numerator * old_scale + normalized * new_scale
        denominator = denominator * old_scale + new_scale
        maximum = next_maximum

    tl.store(out_ptr + row * hidden + cols, numerator / denominator, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _block_residual_bwd(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    output_ptr,
    grad_output_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    n_rows,
    n_blocks,
    hidden,
    eps,
    scale,
    NEEDS_BLOCK: tl.constexpr,
    NEEDS_PARTIAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    query = tl.load(query_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    grad_output = tl.load(grad_output_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    output = tl.load(output_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    grad_dot_output = tl.sum(grad_output * output, 0)

    # First pass recomputes log-sum-exp; the second recomputes p(state) and its input
    # gradient. This avoids saving the normalized stack and probability tensor.
    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.zeros((), tl.float32)
    for state in range(n_blocks + 1):
        if state < n_blocks:
            ptr = blocks_ptr + row * n_blocks * hidden + state * hidden + cols
        else:
            ptr = partial_ptr + row * hidden + cols
        values = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / hidden + eps)
        normalized = values * inverse_rms
        score = tl.sum(normalized * query, 0) * scale
        next_maximum = tl.maximum(maximum, score)
        old_scale = tl.exp(maximum - next_maximum)
        new_scale = tl.exp(score - next_maximum)
        denominator = denominator * old_scale + new_scale
        maximum = next_maximum

    for state in range(n_blocks + 1):
        if state < n_blocks:
            values_ptr = blocks_ptr + row * n_blocks * hidden + state * hidden + cols
            grad_ptr = grad_blocks_ptr + row * n_blocks * hidden + state * hidden + cols
        else:
            values_ptr = partial_ptr + row * hidden + cols
            grad_ptr = grad_partial_ptr + row * hidden + cols

        values = tl.load(values_ptr, mask=mask, other=0.0).to(tl.float32)
        inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / hidden + eps)
        normalized = values * inverse_rms
        score = tl.sum(normalized * query, 0) * scale
        probability = tl.exp(score - maximum) / denominator

        # dscore = p * (dY·normalized_state - dY·output), the softmax Jacobian.
        score_grad = probability * (tl.sum(grad_output * normalized, 0) - grad_dot_output)
        grad_normalized = probability * grad_output + (scale * score_grad) * query
        rms_projection = tl.sum(grad_normalized * normalized, 0) / hidden
        grad_values = inverse_rms * (grad_normalized - normalized * rms_projection)
        if state < n_blocks:
            if NEEDS_BLOCK:
                tl.store(grad_ptr, grad_values, mask=mask)
        else:
            if NEEDS_PARTIAL:
                tl.store(grad_ptr, grad_values, mask=mask)


class _BlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, query, eps: float):
        rows = partial_block_states.numel() // partial_block_states.shape[-1]
        hidden = partial_block_states.shape[-1]
        n_blocks = block_states.shape[-2]
        out = torch.empty((rows, hidden), device=partial_block_states.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _block_residual_fwd[(rows,)](
            block_states,
            partial_block_states,
            query,
            out,
            rows,
            n_blocks,
            hidden,
            eps,
            hidden**-0.5,
            BLOCK_H=block_h,
            num_warps=8,
        )
        ctx.save_for_backward(block_states, partial_block_states, query, out)
        ctx.eps = eps
        ctx.hidden = hidden
        ctx.needs_block = ctx.needs_input_grad[0]
        ctx.needs_partial = ctx.needs_input_grad[1]
        return out.view(*partial_block_states.shape[:-1], 1, hidden)

    @staticmethod
    def backward(ctx, grad_output):
        block_states, partial_block_states, query, out = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Keep gradgrad/create_graph users on ordinary PyTorch ops. The Triton
            # backward is intentionally first-order only.
            with torch.enable_grad():
                stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
                normalized = torch.nn.functional.rms_norm(stacked, (ctx.hidden,), eps=ctx.eps)
                q = query.float().reshape(-1, ctx.hidden)
                probabilities = (normalized @ q.T * (ctx.hidden**-0.5)).softmax(dim=-2)
                reference = probabilities.transpose(-1, -2) @ normalized
                requested = []
                requested_indices = []
                for index, tensor in enumerate((block_states, partial_block_states)):
                    if tensor.requires_grad:
                        requested.append(tensor)
                        requested_indices.append(index)
                calculated = torch.autograd.grad(
                    reference,
                    requested,
                    grad_output,
                    create_graph=True,
                    allow_unused=True,
                )
                result = [None, None, None, None]
                for index, gradient in zip(requested_indices, calculated, strict=True):
                    result[index] = gradient
                return tuple(result)
        rows = partial_block_states.numel() // ctx.hidden
        grad_output = grad_output.contiguous().view(rows, ctx.hidden)
        grad_blocks = torch.empty_like(block_states) if ctx.needs_block else block_states
        grad_partial = torch.empty_like(partial_block_states) if ctx.needs_partial else partial_block_states
        _block_residual_bwd[(rows,)](
            block_states,
            partial_block_states,
            query,
            out,
            grad_output,
            grad_blocks,
            grad_partial,
            rows,
            block_states.shape[-2],
            ctx.hidden,
            ctx.eps,
            ctx.hidden**-0.5,
            NEEDS_BLOCK=ctx.needs_block,
            NEEDS_PARTIAL=ctx.needs_partial,
            BLOCK_H=triton.next_power_of_2(ctx.hidden),
            num_warps=8,
        )
        return (
            grad_blocks if ctx.needs_block else None,
            grad_partial if ctx.needs_partial else None,
            None,
            None,
        )


def fused_block_attention_residual(block_states, partial_block_states, query, eps: float):
    """Run the experimental Q=1 path, or return None for the caller's reference fallback."""
    if not (block_states.is_cuda and partial_block_states.is_cuda and query.is_cuda):
        return None
    if block_states.device != partial_block_states.device or block_states.device != query.device:
        return None
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return None
    # The original matmuls can be autocast even after the explicit float() casts.
    if torch.is_autocast_enabled("cuda"):
        return None
    if query.requires_grad or query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if block_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if partial_block_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if not (block_states.is_contiguous() and partial_block_states.is_contiguous() and query.is_contiguous()):
        return None
    if block_states.ndim < 2 or partial_block_states.ndim < 1:
        return None
    hidden = partial_block_states.shape[-1]
    rows = partial_block_states.numel() // hidden if hidden else 0
    if hidden == 0 or rows == 0 or query.numel() != hidden:
        return None
    if block_states.shape[:-2] != partial_block_states.shape[:-1] or block_states.shape[-1] != hidden:
        return None
    if type(eps) not in (float, int):
        return None
    return _BlockResidual.apply(block_states, partial_block_states, query, float(eps))
