"""Inkling expert softcapped SwiGLU on row-strided gate and up projections."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp, tanh

_ROWS = 4
_COLS = 256
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit(
    do_not_specialize=["rows", "width", "gate_stride", "up_stride", "grad_row", "grad_col", "out_stride"],
    do_not_specialize_on_alignment=["gate", "up", "grad", "out", "dup"],
)
def _softcapped_swiglu_kernel(
    gate,
    up,
    grad,
    out,
    dup,
    rows,
    width,
    gate_stride,
    up_stride,
    grad_row,
    grad_col,
    out_stride,
    gate_cap,
    up_cap,
    inv_gate,
    inv_up,
    BACKWARD: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    tiles = tl.cdiv(width, COLS)
    program = tl.program_id(0)
    row = (program // tiles).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = (program % tiles) * COLS + tl.arange(0, COLS)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    g = tl.load(gate + row[:, None] * gate_stride + col[None, :], mask, 0).to(tl.float32)
    u = tl.load(up + row[:, None] * up_stride + col[None, :], mask, 0).to(tl.float32)
    tg = tanh(g * inv_gate)
    tu = tanh(u * inv_up)
    sig = tl.div_rn(1.0, 1.0 + exp(-g))
    capped_g = tg * gate_cap
    capped_u = tu * up_cap
    activated = capped_g * sig
    offset = row[:, None] * out_stride + col[None, :]
    if BACKWARD:
        dy = tl.load(grad + row[:, None] * grad_row + col.to(tl.int64)[None, :] * grad_col, mask, 0).to(tl.float32)
        da = dy * capped_u
        dg = (da * sig * gate_cap) * (1.0 - tg * tg) * inv_gate
        dg += (da * capped_g) * (1.0 - sig) * sig
        du = (dy * activated * up_cap) * (1.0 - tu * tu) * inv_up
        tl.store(out + offset, dg, mask)
        tl.store(dup + offset, du, mask)
    else:
        tl.store(out + offset, activated * capped_u, mask)


def _launch(gate, up, caps, grad=None, packed_bwd: bool = False):
    rows, width = gate.shape
    if grad is not None and packed_bwd:
        d_packed = torch.empty((rows, 2 * width), device=gate.device, dtype=gate.dtype)
        out, dup = d_packed[:, :width], d_packed[:, width:]
        out_stride = d_packed.stride(0)
    else:
        d_packed = None
        out = torch.empty_like(gate, memory_format=torch.contiguous_format)
        dup = torch.empty_like(out) if grad is not None else out
        out_stride = out.stride(0)
    if gate.numel():
        dy = gate if grad is None else grad
        with torch.cuda.device(gate.device):
            _softcapped_swiglu_kernel[(triton.cdiv(rows, _ROWS) * triton.cdiv(width, _COLS),)](
                gate,
                up,
                dy,
                out,
                dup,
                rows,
                width,
                gate.stride(0),
                up.stride(0),
                *dy.stride(),
                out_stride,
                *caps,
                1.0 / caps[0],
                1.0 / caps[1],
                grad is not None,
                _ROWS,
                _COLS,
            )
    if packed_bwd and grad is not None:
        return d_packed, None
    return out, dup


def _differentiable_partials(gate, up, caps):
    g = gate.float()
    tg, tu = torch.tanh(g / caps[0]), torch.tanh(up.float() / caps[1])
    cg, cu, sig = tg * caps[0], tu * caps[1], torch.sigmoid(g)
    return cu * (sig * (1.0 - tg.square()) + cg * sig * (1.0 - sig)), cg * sig * (1.0 - tu.square())


class SoftcappedSwiGLU(torch.autograd.Function):
    """One projection-sized output. Backward recomputes both caps and the sigmoid from the original halves."""

    @staticmethod
    def forward(gate, up, caps):
        out, _ = _launch(gate, up, caps)
        return out

    @staticmethod
    def setup_context(ctx, inputs, output):
        gate, up, ctx.caps = inputs
        ctx.save_for_backward(gate, up)
        ctx.save_for_forward(gate, up)

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        if torch.is_grad_enabled():
            dg, du = _differentiable_partials(gate, up, ctx.caps)
            return (grad * dg).to(gate.dtype), (grad * du).to(up.dtype), None
        dg, du = _launch(gate, up, ctx.caps, grad)
        return dg, du, None

    @staticmethod
    def jvp(ctx, grad_gate, grad_up, grad_caps):
        gate, up = ctx.saved_tensors
        dg, du = _differentiable_partials(gate, up, ctx.caps)
        return (grad_gate * dg + grad_up * du).to(gate.dtype)


class SoftcappedSwiGLUPacked(torch.autograd.Function):
    """Packed ``[gate | up]`` input -> direct ``d_gate_up`` output in backward, avoiding SplitBackward0 copies."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, caps: tuple[float, float]):
        width = gate_up.shape[-1] // 2
        out, _ = _launch(gate_up[:, :width], gate_up[:, width:], caps)
        ctx.save_for_backward(gate_up)
        ctx.caps = caps
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        width = gate_up.shape[-1] // 2
        if torch.is_grad_enabled():
            gate, up = gate_up[:, :width], gate_up[:, width:]
            dg, du = _differentiable_partials(gate, up, ctx.caps)
            return torch.cat([(grad * dg).to(gate.dtype), (grad * du).to(up.dtype)], dim=-1), None
        d_packed, _ = _launch(gate_up[:, :width], gate_up[:, width:], ctx.caps, grad, packed_bwd=True)
        return d_packed, None


def warm_softcapped_swiglu(device: torch.device, caps: tuple[float, float]) -> None:
    """Warm both directions for all supported dtypes. Token count, width and row strides stay runtime arguments."""
    for dtype in SUPPORTED_DTYPES:
        packed = torch.zeros(_ROWS, 2 * _COLS, dtype=dtype, device=device)
        gate, up = packed.chunk(2, -1)
        out, _ = _launch(gate, up, caps)
        _launch(gate, up, caps, out)
