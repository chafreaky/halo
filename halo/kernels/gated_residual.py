"""Triton kernels for Flash-Next's gated residual: the per-stream RMS norm and the gated stream mix, each an autograd
function. Every row is one program's work with no atomic, so a run is repeatable, and the hidden size is a runtime
argument: one compile per stream dtype and count serves every row count."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from halo.kernels.hyper_connection import inject_streams, require_shape

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512
# Rows whose fp32 products the norm weight's gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


def _require_streams(features: int, streams: int) -> None:
    if streams < 1 or features < 1 or features % streams:
        raise ValueError(f"{features} features do not split into {streams} streams")


@triton.jit
def _norm_fwd_kernel(x_ptr, weight_ptr, out_ptr, rstd_ptr, streams, hidden, eps, BLOCK: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + group, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + cols, ((x * rstd) * (1.0 + weight)).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _norm_bwd_kernel(grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, streams, hidden, BLOCK: tl.constexpr):
    # With y = r * x * (1 + w) and r = rsqrt(mean(x^2) + eps): dx = r * dy * (1 + w) - x * r^3 * mean(dy * (1 + w) * x).
    group = tl.program_id(0).to(tl.int64)
    base = group * hidden
    weight_base = (group % streams) * hidden
    rstd = tl.load(rstd_ptr + group)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot += grad * (1.0 + weight) * x
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + weight_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = grad * (1.0 + weight) * rstd - x * coefficient
        tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _mix_cells(streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, S_PAD)
    in_col = cols < hidden
    cells = row * streams * hidden + lane[:, None] * hidden + cols[None, :]
    return row, cols, in_col, cells, (lane[:, None] < streams) & in_col[None, :]


@triton.jit
def _mix_fwd_kernel(up_ptr, normed_ptr, mixed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = mixed_ptr.dtype.element_ty
    # The eager form rounds the gate, the product and the mean to the streams' dtype.
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product = (gate * normed).to(dtype).to(tl.float32)
    tl.store(mixed_ptr + row * hidden + cols, (tl.sum(product, axis=0) / streams).to(dtype), mask=in_col)


@triton.jit
def _mix_bwd_kernel(
    up_ptr, normed_ptr, grad_ptr, dup_ptr, dnormed_ptr, streams, hidden, S_PAD: tl.constexpr, BLOCK: tl.constexpr
):
    row, cols, in_col, cells, in_cell = _mix_cells(streams, hidden, S_PAD, BLOCK)
    dtype = dup_ptr.dtype.element_ty
    gate = tl.sigmoid(tl.load(up_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
    normed = tl.load(normed_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    product_grad = (tl.load(grad_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32) / streams).to(dtype)
    product_grad = product_grad.to(tl.float32)[None, :]
    gate_grad = (product_grad * normed).to(dtype).to(tl.float32)
    tl.store(dup_ptr + cells, (gate_grad * (1.0 - gate) * gate).to(dtype), mask=in_cell)
    tl.store(dnormed_ptr + cells, (product_grad * gate).to(dtype), mask=in_cell)


@triton.jit
def _message_gate_offsets(offsets, hidden, rows_per_batch, row_stride, batch_stride):
    rows = offsets // hidden
    cols = offsets % hidden
    batches = rows // rows_per_batch
    rows_in_batch = rows % rows_per_batch
    return batches * batch_stride + rows_in_batch * row_stride + cols


@triton.jit(do_not_specialize=["n"])
def _inkling2_message_gate_mix_fwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gain_ptr,
    out_ptr,
    forget_q_ptr,
    gain_q_ptr,
    n,
    hidden_row_stride,
    hidden_batch_stride,
    message_row_stride,
    message_batch_stride,
    forget_row_stride,
    forget_batch_stride,
    gain_row_stride,
    gain_batch_stride,
    rows_per_batch,
    hidden,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    hidden_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, hidden_row_stride, hidden_batch_stride)
    message_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, message_row_stride, message_batch_stride)
    forget_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, forget_row_stride, forget_batch_stride)
    gain_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, gain_row_stride, gain_batch_stride)
    hidden_value = tl.load(hidden_ptr + hidden_offsets, mask, other=0.0).to(tl.float32)
    message_value = tl.load(message_ptr + message_offsets, mask, other=0.0).to(tl.float32)
    forget = libdevice.tanh(tl.load(forget_ptr + forget_offsets, mask, other=0.0).to(tl.float32))
    gain = libdevice.tanh(tl.load(gain_ptr + gain_offsets, mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offsets, ((1.0 - forget) * hidden_value + gain * message_value).to(out_ptr.dtype.element_ty), mask)
    tl.store(forget_q_ptr + offsets, tl.clamp(libdevice.rint(forget * 127.0), -127.0, 127.0).to(tl.int8), mask)
    tl.store(gain_q_ptr + offsets, tl.clamp(libdevice.rint(gain * 127.0), -127.0, 127.0).to(tl.int8), mask)


@triton.jit(do_not_specialize=["n"])
def _inkling2_message_gate_mix_bwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gain_ptr,
    grad_ptr,
    dhidden_ptr,
    dmessage_ptr,
    dforget_ptr,
    dgain_ptr,
    n,
    hidden_row_stride,
    hidden_batch_stride,
    message_row_stride,
    message_batch_stride,
    forget_row_stride,
    forget_batch_stride,
    gain_row_stride,
    gain_batch_stride,
    grad_row_stride,
    grad_batch_stride,
    rows_per_batch,
    hidden,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    hidden_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, hidden_row_stride, hidden_batch_stride)
    message_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, message_row_stride, message_batch_stride)
    forget_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, forget_row_stride, forget_batch_stride)
    gain_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, gain_row_stride, gain_batch_stride)
    grad_offsets = _message_gate_offsets(offsets, hidden, rows_per_batch, grad_row_stride, grad_batch_stride)
    hidden_value = tl.load(hidden_ptr + hidden_offsets, mask, other=0.0).to(tl.float32)
    message_value = tl.load(message_ptr + message_offsets, mask, other=0.0).to(tl.float32)
    forget = tl.load(forget_ptr + offsets, mask, other=0).to(tl.float32) * (1.0 / 127.0)
    gain = tl.load(gain_ptr + offsets, mask, other=0).to(tl.float32) * (1.0 / 127.0)
    grad = tl.load(grad_ptr + grad_offsets, mask, other=0.0).to(tl.float32)
    tl.store(dhidden_ptr + offsets, (grad * (1.0 - forget)).to(dhidden_ptr.dtype.element_ty), mask)
    tl.store(dmessage_ptr + offsets, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask)
    # CUDA tanh_backward rounds 1 - y*y once. Keep the surrounding multiply unfused.
    tl.store(dforget_ptr + offsets, (grad * (-hidden_value) * libdevice.fma(-forget, forget, 1.0)).to(dforget_ptr.dtype.element_ty), mask)
    tl.store(dgain_ptr + offsets, (grad * message_value * libdevice.fma(-gain, gain, 1.0)).to(dgain_ptr.dtype.element_ty), mask)


def _message_gate_layout(value: torch.Tensor) -> tuple[int, int, int] | None:
    """Return row stride, batch stride and rows per batch for a unit-inner-stride 1D to 3D view."""
    if value.ndim not in (1, 2, 3) or value.stride(-1) != 1:
        return None
    hidden = value.shape[-1]
    if value.ndim == 1:
        return 0, 0, 1
    row_stride = value.stride(-2)
    if row_stride < hidden:
        return None
    if value.ndim == 2:
        return row_stride, 0, value.shape[0]
    rows_per_batch = value.shape[1]
    batch_stride = value.stride(0)
    if batch_stride < (rows_per_batch - 1) * row_stride + hidden:
        return None
    return row_stride, batch_stride, rows_per_batch


class _Inkling2MessageGateMix(torch.autograd.Function):
    """Fuse only Inkling-2-Mini's final tanh and mix; its norm and projection modules still run normally."""

    @staticmethod
    def forward(ctx, hidden, message, forget_logits, gain_logits):
        values = (hidden, message, forget_logits, gain_logits)
        layouts = tuple(_message_gate_layout(value) for value in values)
        if any(layout is None for layout in layouts):
            raise ValueError("message-gate Triton inputs must be 1D to 3D with unit inner stride")
        rows_per_batch = hidden.shape[-2] if hidden.ndim == 3 else hidden.shape[0] if hidden.ndim == 2 else 1
        out = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
        forget_q = torch.empty(hidden.shape, device=hidden.device, dtype=torch.int8)
        gain_q = torch.empty(hidden.shape, device=hidden.device, dtype=torch.int8)
        _inkling2_message_gate_mix_fwd_kernel[(triton.cdiv(hidden.numel(), 512),)](
            hidden,
            message,
            forget_logits,
            gain_logits,
            out,
            forget_q,
            gain_q,
            hidden.numel(),
            *[stride for layout in layouts for stride in layout[:2]],
            rows_per_batch,
            hidden.shape[-1],
            BLOCK=512,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(hidden, message, forget_q, gain_q)
        ctx.forget_dtype = forget_logits.dtype
        ctx.gain_dtype = gain_logits.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hidden, message, forget_q, gain_q = ctx.saved_tensors
        values = (hidden, message, forget_q, gain_q)
        layouts = tuple(_message_gate_layout(value) for value in values)
        grad_layout = _message_gate_layout(grad_out)
        if torch.is_grad_enabled() or grad_layout is None or any(layout is None for layout in layouts):
            forget = forget_q.float() * (1.0 / 127.0)
            gain = gain_q.float() * (1.0 / 127.0)
            return (
                (grad_out.float() * (1.0 - forget)).to(hidden.dtype),
                (grad_out.float() * gain).to(message.dtype),
                (grad_out.float() * (-hidden.float()) * (1.0 - forget * forget)).to(ctx.forget_dtype),
                (grad_out.float() * message.float() * (1.0 - gain * gain)).to(ctx.gain_dtype),
            )

        rows_per_batch = hidden.shape[-2] if hidden.ndim == 3 else hidden.shape[0] if hidden.ndim == 2 else 1
        out_dtypes = (hidden.dtype, message.dtype, ctx.forget_dtype, ctx.gain_dtype)
        gradients = tuple(
            torch.empty(value.shape, device=value.device, dtype=dt) for value, dt in zip(values, out_dtypes)
        )
        _inkling2_message_gate_mix_bwd_kernel[(triton.cdiv(hidden.numel(), 512),)](
            hidden,
            message,
            forget_q,
            gain_q,
            grad_out,
            *gradients,
            hidden.numel(),
            *[stride for layout in layouts for stride in layout[:2]],
            *grad_layout[:2],
            rows_per_batch,
            hidden.shape[-1],
            BLOCK=512,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return gradients


class _GroupedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
        _require_streams(weight.numel(), streams)
        require_shape(x, (x.numel() // weight.numel(), weight.numel()), "x")
        x, weight = x.contiguous(), weight.contiguous()
        hidden = weight.numel() // streams
        out = torch.empty_like(x)
        rstd = torch.empty(x.shape[0] * streams, device=x.device, dtype=torch.float32)
        _norm_fwd_kernel[(rstd.numel(),)](x, weight, out, rstd, streams, hidden, eps, BLOCK=_block(hidden))
        ctx.save_for_backward(x, weight, rstd)
        ctx.streams = streams
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        streams = ctx.streams
        hidden = weight.numel() // streams
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        _norm_bwd_kernel[(rstd.numel(),)](grad_out, x, weight, rstd, dx, streams, hidden, BLOCK=_block(hidden))
        dweight = None
        if ctx.needs_input_grad[1]:
            dweight = torch.zeros(streams, hidden, device=x.device, dtype=torch.float32)
            for start in range(0, x.shape[0], _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x[start:stop].float().view(-1, streams, hidden)
                normalized = normalized * rstd[start * streams : stop * streams].view(-1, streams, 1)
                dweight += (grad_out[start:stop].float().view(-1, streams, hidden) * normalized).sum(0)
            dweight = dweight.reshape(weight.shape).to(weight.dtype)
        return dx, dweight, None, None


class _GateMix(torch.autograd.Function):
    """``mean_streams(sigmoid(up) * normed)`` for ``up = Linear(silu(down / N))``: the activation and ``up`` are
    recomputed backward, so the graph holds ``normed`` and ``down`` only."""

    @staticmethod
    def forward(ctx, normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
        _require_streams(w_up.shape[0], streams)
        require_shape(normed, (normed.numel() // w_up.shape[0], w_up.shape[0]), "normed")
        normed, down, w_up = normed.contiguous(), down.contiguous(), w_up.contiguous()
        hidden = w_up.shape[0] // streams
        up = F.linear(F.silu(down / streams), w_up)
        mixed = torch.empty(normed.shape[0], hidden, device=normed.device, dtype=normed.dtype)
        grid = (normed.shape[0], triton.cdiv(hidden, _block(hidden)))
        _mix_fwd_kernel[grid](
            up, normed, mixed, streams, hidden, S_PAD=triton.next_power_of_2(streams), BLOCK=_block(hidden)
        )
        ctx.save_for_backward(normed, down, w_up)
        ctx.streams = streams
        return mixed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        normed, down, w_up = ctx.saved_tensors
        streams = ctx.streams
        hidden = w_up.shape[0] // streams
        scaled = down / streams
        activation = F.silu(scaled)
        up = F.linear(activation, w_up)
        dup, dnormed = torch.empty_like(up), torch.empty_like(normed)
        grid = (normed.shape[0], triton.cdiv(hidden, _block(hidden)))
        _mix_bwd_kernel[grid](
            up, normed, grad_out.contiguous(), dup, dnormed, streams, hidden,
            S_PAD=triton.next_power_of_2(streams), BLOCK=_block(hidden),
        )  # fmt: skip
        ddown = dw_up = None
        if ctx.needs_input_grad[1]:
            ddown = torch.ops.aten.silu_backward(dup @ w_up, scaled) / streams
        if ctx.needs_input_grad[2]:
            dw_up = dup.t() @ activation
        return dnormed, ddown, dw_up, None


def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, streams: int) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` per group of ``weight.numel() / streams`` features, for ``[rows,
    streams * hidden]`` ``x`` and a ``[streams * hidden]`` ``weight``, computed in fp32 and stored in ``x``'s dtype."""
    return _GroupedRMSNorm.apply(x, weight, eps, streams)


def gate_mix(normed: torch.Tensor, down: torch.Tensor, w_up: torch.Tensor, streams: int) -> torch.Tensor:
    """``(sigmoid(F.linear(silu(down / streams), w_up)) * normed).view(rows, streams, hidden).mean(-2)`` for ``[rows,
    streams * hidden]`` ``normed``, ``[rows, rank]`` ``down`` and a ``[streams * hidden, rank]`` ``w_up``; the roundings
    to the streams' dtype are the eager form's."""
    return _GateMix.apply(normed, down, w_up, streams)


def _inkling2_message_gate_mix_eager(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, gain_logits: torch.Tensor
) -> torch.Tensor:
    forget = torch.tanh(forget_logits)
    gain = torch.tanh(gain_logits)
    return (1.0 - forget) * hidden + gain * message


def inkling2_message_gate_mix(
    hidden: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    gain_logits: torch.Tensor,
    *,
    projection_outputs: bool = False,
) -> torch.Tensor:
    """Fuse Inkling-2-Mini's final fp32 ``tanh`` gates and elementwise mix on CUDA row-strided inputs.

    The caller must run its norm and projection modules first. CPU, compiled, inference, transformed, subclassed,
    non-fp32, unsupported-stride, or mismatched inputs use the eager arithmetic.
    """
    values = (hidden, message, forget_logits, gain_logits)
    if (
        torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or torch._C._are_functorch_transforms_active()
        or any(type(value) is not torch.Tensor for value in values)
        or any(value.device.type != "cuda" for value in values)
        or any(value.dtype not in (torch.float32, torch.bfloat16) for value in values[:2])
        or any(
            value.dtype not in ((torch.bfloat16, torch.float32) if projection_outputs else (torch.float32,))
            for value in values[2:]
        )
        or any(_message_gate_layout(value) is None for value in values)
        or any(value.device != hidden.device for value in values[1:])
        or any(value.shape != hidden.shape for value in values[1:])
        or not hidden.numel()
        or any(torch.is_inference(value) for value in values)
    ):
        if projection_outputs:
            forget_logits, gain_logits = forget_logits.float(), gain_logits.float()
            values = (hidden, message, forget_logits, gain_logits)
        return _inkling2_message_gate_mix_eager(*values)
    return _Inkling2MessageGateMix.apply(*values)


def warm_inkling2_message_gate_mix(device: torch.device, *, projection_outputs: bool = False) -> None:
    """Compile forward and backward on the decoder's unbound, row-strided fp32 layout before the run."""
    sequence, hidden_size = 17, 2304
    for batch in (1, 8):
        hidden_source = torch.zeros(batch, sequence, 3, hidden_size, device=device, requires_grad=True)
        message_source = torch.zeros(batch, sequence, 4, hidden_size, device=device, requires_grad=True)
        hidden = hidden_source.unbind(-2)[0]
        message = message_source.unbind(-2)[0]
        logit_dtype = torch.bfloat16 if projection_outputs else torch.float32
        forget = torch.zeros(batch, sequence, hidden_size, device=device, dtype=logit_dtype, requires_grad=True)
        gain = torch.zeros_like(forget, requires_grad=True)
        values = (hidden, message, forget, gain)
        out = inkling2_message_gate_mix(*values, projection_outputs=projection_outputs)
        if out.grad_fn is None or "Inkling2MessageGateMixBackward" not in type(out.grad_fn).__name__:
            raise RuntimeError("message-gate strided kernel warm-up fell back to eager arithmetic")
        torch.autograd.grad(out, (hidden_source, message_source, forget, gain), torch.ones_like(out))


def warm_gated_residual_kernels(
    device: torch.device,
    dtype: torch.dtype,
    norm_weight_dtype: torch.dtype,
    streams: int,
    hidden: int,
    eps: float,
    rank: int,
) -> None:
    """Compile every kernel of the gated residual and the injection for one row, forward and backward, for a norm
    ``eps`` and a mix projection of ``rank`` features. Rank-local."""
    options = {"device": device, "requires_grad": True}
    width = streams * hidden
    x = torch.zeros(1, width, dtype=dtype, **options)
    norm_weight = torch.zeros(width, dtype=norm_weight_dtype, **options)
    down = torch.zeros(1, rank, dtype=dtype, **options)
    w_up = torch.zeros(width, rank, dtype=dtype, **options)
    gate = torch.zeros(1, streams, dtype=dtype, **options)
    mixed = gate_mix(grouped_rms_norm(x, norm_weight, eps, streams), down, w_up, streams)
    out = inject_streams(mixed, x.view(1, streams, hidden), gate)
    torch.autograd.grad(out, (x, norm_weight, down, w_up, gate), torch.ones_like(out))
