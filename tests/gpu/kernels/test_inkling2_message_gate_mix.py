#!/usr/bin/env python
"""Preflight the fused fp32 message gate on the packed token shapes in the RTX stock profile."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from halo.kernels.gated_residual import inkling2_message_gate_mix, warm_inkling2_message_gate_mix
from tests.common.harness import gpu_test_main, record_check

HIDDEN = 2304
# Exact ``length x microbatch`` rows measured for Inkling-2-Mini in the RTX reference profile.
PACKED_SHAPES = ((1024, 1), (1024, 8), (2048, 1), (2048, 5), (4096, 1), (4096, 2), (8192, 1))


def _reference(values):
    hidden, message, forget_logits, gain_logits = values
    return (1.0 - torch.tanh(forget_logits)) * hidden + torch.tanh(gain_logits) * message


def _compare_shape(length: int, batch: int) -> None:
    shape = (batch, length, HIDDEN)
    generator = torch.Generator(device="cuda").manual_seed(length * 100 + batch)
    values = tuple(torch.randn(shape, device="cuda", generator=generator, requires_grad=True) for _ in range(4))
    reference_values = tuple(value.detach().clone().requires_grad_() for value in values)
    cotangent = torch.randn(shape, device="cuda", generator=generator)
    actual = inkling2_message_gate_mix(*values)
    expected = _reference(reference_values)
    actual_grads = torch.autograd.grad(actual, values, cotangent)
    expected_grads = torch.autograd.grad(expected, reference_values, cotangent)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-6, atol=3e-6)
    del actual, expected, values, reference_values, actual_grads, expected_grads, cotangent
    torch.cuda.empty_cache()


def _profile_one_pair() -> Counter[str]:
    shape = (1, 2048, HIDDEN)
    values = tuple(torch.randn(shape, device="cuda", requires_grad=True) for _ in range(4))
    cotangent = torch.randn(shape, device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        output = inkling2_message_gate_mix(*values)
        torch.autograd.grad(output, values, cotangent)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="inkling2-message-gate-profile-") as temporary:
        trace = Path(temporary) / "trace.json"
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return Counter(event["name"] for event in events if event.get("cat") == "kernel")


def _higher_order_gradients() -> None:
    shape = (1, 7, 48)
    values = tuple(torch.randn(shape, device="cuda", requires_grad=True) for _ in range(4))
    output = inkling2_message_gate_mix(*values)
    first = torch.autograd.grad(output.square().sum(), values, create_graph=True)
    second = torch.autograd.grad(sum(grad.square().sum() for grad in first), values)
    assert all(torch.isfinite(grad).all() for grad in (*first, *second))


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate_mix", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    warm_inkling2_message_gate_mix(ctx.device)
    for length, batch in PACKED_SHAPES:
        record_check(checks, f"packed[{length}x{batch}]", lambda: _compare_shape(length, batch))
    record_check(checks, "higher_order_eager_backward", _higher_order_gradients)
    kernels = _profile_one_pair()
    forward = {name: count for name, count in kernels.items() if "inkling2_message_gate_mix_fwd_kernel" in name}
    backward = {name: count for name, count in kernels.items() if "inkling2_message_gate_mix_bwd_kernel" in name}

    def check_launch_counts():
        assert sum(forward.values()) == 1 and sum(backward.values()) == 1, kernels
        assert sum(kernels.values()) == 2, kernels

    record_check(checks, "one_fused_forward_and_backward_launch", check_launch_counts)
    return {"checks": checks, "metrics": {"profiled_cuda_kernels": dict(kernels)}}


if __name__ == "__main__":
    run()
