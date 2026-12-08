#!/usr/bin/env python
"""Compare the eager and fused Inkling-2-Loop bf16 gate at batch-one and packed row sizes.

HALO_INKLING_OUTPUT_GATE=1 python tests/gpu/profiling/benchmark_inkling2_output_gate.py
"""

import time
from functools import partial

import torch

from halo.kernels import inkling2_output_gate

_HIDDEN = 3072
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


def _check_higher_order_fallback(fused) -> None:
    attention = torch.randn((1, 7, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn_like(attention, requires_grad=True)
    probe = torch.randn_like(attention)
    rows = []
    for function in (_eager, fused):
        output = function(attention, logits)
        first = torch.autograd.grad(output, (attention, logits), probe, create_graph=True)
        second = torch.autograd.grad(sum(value.float().square().sum() for value in first), (attention, logits))
        rows.append(second)
    for actual, expected in zip(rows[1], rows[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=0.03125)


def _check_unsupported_layout_fallback(sigmoid_table: torch.Tensor) -> None:
    attention = torch.randn((1, 32, 7), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    logits = torch.randn_like(attention)
    actual = inkling2_output_gate.inkling2_loop_output_gate(attention, logits, sigmoid_table)
    expected = _eager(attention, logits)
    assert not attention.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _check_all_bf16_patterns(fused) -> None:
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    logits = bits.view(torch.bfloat16).reshape(1, -1).requires_grad_()
    values = logits.detach().float()
    assert torch.isfinite(values).sum().item() == 65280
    assert torch.isinf(values).sum().item() == 2
    assert torch.isnan(values).sum().item() == 254
    patterns = logits.detach().view(torch.int16)
    assert patterns[0, 0].item() == 0x0000
    assert patterns[0, 0x8000].item() == -32768
    attention = torch.ones_like(logits, requires_grad=True)
    probe = torch.ones_like(logits)
    expected = _scored(_eager, attention, logits, probe)
    actual = _scored(fused, attention, logits, probe)
    for actual_tensor, expected_tensor in zip((actual[0], *actual[1]), (expected[0], *expected[1]), strict=True):
        actual_bits = actual_tensor.view(torch.int16).flatten()
        expected_bits = expected_tensor.view(torch.int16).flatten()
        mismatches = (actual_bits != expected_bits).nonzero().flatten()
        if mismatches.numel():
            sample = mismatches[:8]
            raise AssertionError(
                f"{mismatches.numel()} encodings differ, input examples={sample.tolist()}, "
                f"actual={actual_bits[sample].tolist()}, expected={expected_bits[sample].tolist()}"
            )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this screen requires CUDA")
    inkling2_output_gate.FUSE_OUTPUT_GATE = True
    warm_stream = torch.cuda.Stream(device="cuda")
    with torch.cuda.stream(warm_stream), torch.inference_mode():
        sigmoid_table = inkling2_output_gate.warm_inkling2_loop_output_gate(torch.device("cuda"))
    if sigmoid_table is None:
        raise RuntimeError("the CUDA sigmoid table was not built")
    assert not torch.is_inference(sigmoid_table), "warm-up must create a regular tensor even in inference mode"
    fused = partial(inkling2_output_gate.inkling2_loop_output_gate, sigmoid_table=sigmoid_table)
    _check_higher_order_fallback(fused)
    _check_unsupported_layout_fallback(sigmoid_table)
    _check_all_bf16_patterns(fused)
    torch.manual_seed(0)
    for batch, tokens in _SHAPES:
        shape = (batch, tokens, _HIDDEN)
        attention = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        logits = torch.randn_like(attention, requires_grad=True)
        probe = torch.randn_like(attention)
        expected = _scored(_eager, attention, logits, probe)
        actual = _scored(fused, attention, logits, probe)
        assert type(actual[0].grad_fn).__name__ == "_OutputGateBackward"
        for got, want in zip((actual[0], *actual[1]), (expected[0], *expected[1]), strict=True):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), shape
        print(
            f"shape={batch}x{tokens}x{_HIDDEN} "
            f"eager/fused forward={_milliseconds(_eager, attention, logits, probe, backward=False):.3f}/"
            f"{_milliseconds(fused, attention, logits, probe, backward=False):.3f} ms "
            f"eager/fused backward={_milliseconds(_eager, attention, logits, probe, backward=True):.3f}/"
            f"{_milliseconds(fused, attention, logits, probe, backward=True):.3f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
