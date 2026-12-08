#!/usr/bin/env python
"""Compare the eager and fused Inkling-2-Loop bf16 gate at batch-one and packed row sizes.

HALO_INKLING_OUTPUT_GATE=1 python tests/gpu/profiling/benchmark_inkling2_output_gate.py
"""

import time

import torch

from halo.kernels import inkling2_output_gate

_HIDDEN = 2304
_SHAPES = ((1, 1024), (8, 1024), (1, 4096), (1, 8192))


def _eager(attention: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return (attention.float() * torch.sigmoid(logits.float())).to(attention.dtype)


def _scored(function, attention: torch.Tensor, logits: torch.Tensor, probe: torch.Tensor):
    output = function(attention, logits)
    gradients = torch.autograd.grad(output, (attention, logits), probe)
    return output, gradients


def _milliseconds(function, attention: torch.Tensor, logits: torch.Tensor, probe: torch.Tensor, *, backward: bool):
    for _ in range(5):
        if backward:
            _scored(function, attention, logits, probe)
        else:
            with torch.no_grad():
                function(attention, logits)
    torch.cuda.synchronize()
    start = time.perf_counter()
    repeats = 30
    for _ in range(repeats):
        if backward:
            _scored(function, attention, logits, probe)
        else:
            with torch.no_grad():
                function(attention, logits)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / repeats


def _check_higher_order_fallback() -> None:
    attention = torch.randn((1, 7, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn_like(attention, requires_grad=True)
    probe = torch.randn_like(attention)
    rows = []
    for function in (_eager, inkling2_output_gate.inkling2_loop_output_gate):
        output = function(attention, logits)
        first = torch.autograd.grad(output, (attention, logits), probe, create_graph=True)
        second = torch.autograd.grad(sum(value.float().square().sum() for value in first), (attention, logits))
        rows.append(second)
    for actual, expected in zip(rows[1], rows[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=0.03125)


def _check_unsupported_layout_fallback() -> None:
    attention = torch.randn((1, 32, 7), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    logits = torch.randn_like(attention)
    actual = inkling2_output_gate.inkling2_loop_output_gate(attention, logits)
    expected = _eager(attention, logits)
    assert not attention.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this screen requires CUDA")
    inkling2_output_gate.FUSE_OUTPUT_GATE = True
    _check_higher_order_fallback()
    _check_unsupported_layout_fallback()
    torch.manual_seed(0)
    for batch, tokens in _SHAPES:
        shape = (batch, tokens, _HIDDEN)
        attention = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        logits = torch.randn_like(attention, requires_grad=True)
        probe = torch.randn_like(attention)
        expected = _scored(_eager, attention, logits, probe)
        actual = _scored(inkling2_output_gate.inkling2_loop_output_gate, attention, logits, probe)
        torch.testing.assert_close(actual[0], expected[0], rtol=0.0, atol=0.0078125)
        for got, want in zip(actual[1], expected[1], strict=True):
            torch.testing.assert_close(got, want, rtol=1e-2, atol=0.015625)
        print(
            f"shape={batch}x{tokens}x{_HIDDEN} "
            f"eager/fused forward={_milliseconds(_eager, attention, logits, probe, backward=False):.3f}/"
            f"{_milliseconds(inkling2_output_gate.inkling2_loop_output_gate, attention, logits, probe, backward=False):.3f} ms "
            f"eager/fused backward={_milliseconds(_eager, attention, logits, probe, backward=True):.3f}/"
            f"{_milliseconds(inkling2_output_gate.inkling2_loop_output_gate, attention, logits, probe, backward=True):.3f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
