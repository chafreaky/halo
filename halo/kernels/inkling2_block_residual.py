"""Fused Inkling block and message attention residuals for frozen query paths (Q >= 1).

Supports independent fp16/bf16/fp32 state dtypes by promoting each load before unweighted
RMS normalization, query scoring, streaming softmax, and weighted read. Saves only a tiny
``[rows, Q]`` log-sum-exp tensor so backward is a single pass per state with zero
materialized normalized stacks or batched FP32 SGEMMs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _load_state(blocks, partial, row, state, n_blocks, hidden, cols, mask):
    if state < n_blocks:
        value = tl.load(blocks + (row * n_blocks + state) * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        value = tl.load(partial + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    return value


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _block_residual_mq_fwd(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    lse_ptr,
    n_rows,
    n_blocks,
    num_q,
    hidden,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    query = tl.load(query_ptr + q_idx * hidden + cols, mask=mask, other=0.0).to(tl.float32)

    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.zeros((), tl.float32)
    numerator = tl.zeros((BLOCK_H,), tl.float32)
    for state in range(n_blocks + 1):
        values = _load_state(blocks_ptr, partial_ptr, row, state, n_blocks, hidden, cols, mask)
        inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / hidden + eps)
        normalized = values * inverse_rms
        score = tl.sum(normalized * query, 0) * scale

        next_maximum = tl.maximum(maximum, score)
        old_scale = tl.exp(maximum - next_maximum)
        new_scale = tl.exp(score - next_maximum)
        numerator = numerator * old_scale + normalized * new_scale
        denominator = denominator * old_scale + new_scale
        maximum = next_maximum

    tl.store(out_ptr + (row * num_q + q_idx) * hidden + cols, numerator / denominator, mask=mask)
    tl.store(lse_ptr + row * num_q + q_idx, maximum + tl.log(denominator))


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _block_residual_mq_bwd(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_dot_out_ptr,
    lse_ptr,
    grad_output_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    n_rows,
    n_blocks,
    num_q,
    hidden,
    eps,
    scale,
    NEEDS_BLOCK: tl.constexpr,
    NEEDS_PARTIAL: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    if state < n_blocks and not NEEDS_BLOCK:
        return
    if state == n_blocks and not NEEDS_PARTIAL:
        return

    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    values = _load_state(blocks_ptr, partial_ptr, row, state, n_blocks, hidden, cols, mask)
    inverse_rms = tl.rsqrt(tl.sum(values * values, 0) / hidden + eps)
    normalized = values * inverse_rms

    grad_normalized = tl.zeros((BLOCK_H,), tl.float32)
    for q_idx in range(num_q):
        query = tl.load(query_ptr + q_idx * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        grad_q = tl.load(grad_output_ptr + (row * num_q + q_idx) * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        gdo_q = tl.load(grad_dot_out_ptr + row * num_q + q_idx)
        lse_q = tl.load(lse_ptr + row * num_q + q_idx)

        score = tl.sum(normalized * query, 0) * scale
        prob = tl.exp(score - lse_q)
        d_dot = tl.sum(grad_q * normalized, 0) - gdo_q
        grad_normalized += prob * grad_q + (scale * prob * d_dot) * query

    rms_projection = tl.sum(grad_normalized * normalized, 0) / hidden
    grad_values = inverse_rms * (grad_normalized - normalized * rms_projection)
    if state < n_blocks:
        tl.store(grad_blocks_ptr + (row * n_blocks + state) * hidden + cols, grad_values, mask=mask)
    else:
        tl.store(grad_partial_ptr + row * hidden + cols, grad_values, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _message_residual_fwd(
    stacked_ptr,
    query_ptr,
    out_ptr,
    lse_ptr,
    n_rows,
    n_blocks,
    num_q,
    hidden,
    scale,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    query = tl.load(query_ptr + q_idx * hidden + cols, mask=mask, other=0.0).to(tl.float32)

    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.zeros((), tl.float32)
    numerator = tl.zeros((BLOCK_H,), tl.float32)
    for state in range(n_blocks):
        normalized = tl.load(stacked_ptr + (row * n_blocks + state) * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        score = tl.sum(normalized * query, 0) * scale

        next_maximum = tl.maximum(maximum, score)
        old_scale = tl.exp(maximum - next_maximum)
        new_scale = tl.exp(score - next_maximum)
        numerator = numerator * old_scale + normalized * new_scale
        denominator = denominator * old_scale + new_scale
        maximum = next_maximum

    tl.store(out_ptr + (row * num_q + q_idx) * hidden + cols, numerator / denominator, mask=mask)
    tl.store(lse_ptr + row * num_q + q_idx, maximum + tl.log(denominator))


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _message_residual_bwd(
    stacked_ptr,
    query_ptr,
    grad_dot_out_ptr,
    lse_ptr,
    grad_output_ptr,
    grad_stacked_ptr,
    n_rows,
    n_blocks,
    num_q,
    hidden,
    scale,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    state = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    normalized = tl.load(stacked_ptr + (row * n_blocks + state) * hidden + cols, mask=mask, other=0.0).to(tl.float32)

    grad_normalized = tl.zeros((BLOCK_H,), tl.float32)
    for q_idx in range(num_q):
        query = tl.load(query_ptr + q_idx * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        grad_q = tl.load(grad_output_ptr + (row * num_q + q_idx) * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        gdo_q = tl.load(grad_dot_out_ptr + row * num_q + q_idx)
        lse_q = tl.load(lse_ptr + row * num_q + q_idx)

        score = tl.sum(normalized * query, 0) * scale
        prob = tl.exp(score - lse_q)
        d_dot = tl.sum(grad_q * normalized, 0) - gdo_q
        grad_normalized += prob * grad_q + (scale * prob * d_dot) * query

    tl.store(grad_stacked_ptr + (row * n_blocks + state) * hidden + cols, grad_normalized, mask=mask)


@triton.jit
def _fused_row_dot_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_rows,
    hidden,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        a = tl.load(a_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += a * b
    tl.store(out_ptr + row, tl.sum(acc, axis=0))


def _fused_row_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    rows = a.shape[:-1]
    hidden = a.shape[-1]
    n_rows = a.numel() // hidden
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty(rows, device=a.device, dtype=torch.float32)
    if n_rows > 0:
        _fused_row_dot_kernel[(n_rows,)](a_c, b_c, out, n_rows, hidden, BLOCK_H=256, num_warps=4)
    return out


class _BlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, query, eps: float):
        hidden = partial_block_states.shape[-1]
        rows = partial_block_states.numel() // hidden
        n_blocks = block_states.shape[-2]
        q_flat = query.reshape(-1, hidden).contiguous()
        num_q = q_flat.shape[0]
        out_dtype = torch.bfloat16 if partial_block_states.is_cuda and partial_block_states.dtype == torch.float32 else partial_block_states.dtype
        out = torch.empty((rows, num_q, hidden), device=partial_block_states.device, dtype=out_dtype)
        lse = torch.empty((rows, num_q), device=partial_block_states.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _block_residual_mq_fwd[(rows, num_q)](
            block_states,
            partial_block_states,
            q_flat,
            out,
            lse,
            rows,
            n_blocks,
            num_q,
            hidden,
            eps,
            hidden**-0.5,
            BLOCK_H=block_h,
            num_warps=8,
        )
        partial_save = partial_block_states.to(torch.bfloat16) if partial_block_states.dtype == torch.float32 else partial_block_states
        ctx.save_for_backward(block_states, partial_save, q_flat, out, lse)
        ctx.block_dtype = block_states.dtype
        ctx.partial_dtype = partial_block_states.dtype
        ctx.eps = eps
        ctx.hidden = hidden
        ctx.num_q = num_q
        ctx.needs_block = ctx.needs_input_grad[0]
        ctx.needs_partial = ctx.needs_input_grad[1]
        return out.view(*partial_block_states.shape[:-1], num_q, hidden)

    @staticmethod
    def backward(ctx, grad_output):
        block_states, partial_block_states, q_flat, out, lse = ctx.saved_tensors
        if torch.is_grad_enabled():
            with torch.enable_grad():
                stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
                normalized = torch.nn.functional.rms_norm(stacked, (ctx.hidden,), eps=ctx.eps)
                q = q_flat.float()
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
        n_blocks = block_states.shape[-2]
        grad_output = grad_output.contiguous().view(rows, ctx.num_q, ctx.hidden)
        grad_dot_out = _fused_row_dot(grad_output, out)
        grad_blocks = torch.empty_like(block_states, dtype=ctx.block_dtype) if ctx.needs_block else block_states
        grad_partial = torch.empty_like(partial_block_states, dtype=ctx.partial_dtype) if ctx.needs_partial else partial_block_states
        if ctx.needs_block or ctx.needs_partial:
            _block_residual_mq_bwd[(rows, n_blocks + 1)](
                block_states,
                partial_block_states,
                q_flat,
                grad_dot_out,
                lse,
                grad_output,
                grad_blocks,
                grad_partial,
                rows,
                n_blocks,
                ctx.num_q,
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


class _MessageResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stacked_states, queries):
        hidden = stacked_states.shape[-1]
        n_blocks = stacked_states.shape[-2]
        rows = stacked_states.numel() // (n_blocks * hidden)
        q_flat = queries.reshape(-1, hidden).contiguous()
        num_q = q_flat.shape[0]
        out_dtype = torch.bfloat16 if stacked_states.is_cuda and stacked_states.dtype == torch.float32 else stacked_states.dtype
        out = torch.empty((rows, num_q, hidden), device=stacked_states.device, dtype=out_dtype)
        lse = torch.empty((rows, num_q), device=stacked_states.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _message_residual_fwd[(rows, num_q)](
            stacked_states,
            q_flat,
            out,
            lse,
            rows,
            n_blocks,
            num_q,
            hidden,
            hidden**-0.5,
            BLOCK_H=block_h,
            num_warps=8,
        )
        ctx.save_for_backward(stacked_states, q_flat, out, lse)
        ctx.stacked_dtype = stacked_states.dtype
        ctx.hidden = hidden
        ctx.num_q = num_q
        return out.view(*stacked_states.shape[:-2], num_q, hidden)

    @staticmethod
    def backward(ctx, grad_output):
        stacked_states, q_flat, out, lse = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        hidden = ctx.hidden
        n_blocks = stacked_states.shape[-2]
        rows = stacked_states.numel() // (n_blocks * hidden)
        grad_output = grad_output.contiguous().view(rows, ctx.num_q, hidden)
        grad_dot_out = _fused_row_dot(grad_output, out)
        grad_stacked = torch.empty_like(stacked_states, dtype=ctx.stacked_dtype)
        _message_residual_bwd[(rows, n_blocks)](
            stacked_states,
            q_flat,
            grad_dot_out,
            lse,
            grad_output,
            grad_stacked,
            rows,
            n_blocks,
            ctx.num_q,
            hidden,
            hidden**-0.5,
            BLOCK_H=triton.next_power_of_2(hidden),
            num_warps=8,
        )
        return grad_stacked, None


def fused_block_attention_residual(block_states, partial_block_states, query, eps: float):
    """Run the fused block residual path for Q >= 1, or return None for fallback."""
    if not (block_states.is_cuda and partial_block_states.is_cuda and query.is_cuda):
        return None
    if block_states.device != partial_block_states.device or block_states.device != query.device:
        return None
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return None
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
    if hidden == 0 or rows == 0 or query.numel() == 0 or query.numel() % hidden != 0:
        return None
    num_q = query.numel() // hidden
    if num_q > 8:
        return None
    if block_states.shape[:-2] != partial_block_states.shape[:-1] or block_states.shape[-1] != hidden:
        return None
    if type(eps) not in (float, int):
        return None
    return _BlockResidual.apply(block_states, partial_block_states, query, float(eps))


def fused_message_attention_residual(stacked_states, queries):
    """Run the fused pre-normalized message residual path, or return None for fallback."""
    if not (stacked_states.is_cuda and queries.is_cuda):
        return None
    if stacked_states.device != queries.device:
        return None
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return None
    if torch.is_autocast_enabled("cuda"):
        return None
    if queries.requires_grad or queries.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if stacked_states.dtype not in (torch.float32, torch.bfloat16) or not stacked_states.is_contiguous():
        return None
    if stacked_states.ndim < 2:
        return None
    hidden = stacked_states.shape[-1]
    n_blocks = stacked_states.shape[-2]
    if hidden == 0 or n_blocks == 0 or queries.numel() == 0 or queries.numel() % hidden != 0:
        return None
    if queries.numel() // hidden > 8:
        return None
    return _MessageResidual.apply(stacked_states, queries)
