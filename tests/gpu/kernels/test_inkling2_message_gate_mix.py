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



def _compare_unbound_layout(batch: int) -> None:
    sequence, hidden_size = 17, HIDDEN
    shape = (batch, sequence, hidden_size)
    generator = torch.Generator(device="cuda").manual_seed(3100 + batch)
    hidden_source = torch.randn(batch, sequence, 3, hidden_size, device="cuda", generator=generator, requires_grad=True)
    message_source = torch.randn(batch, sequence, 4, hidden_size, device="cuda", generator=generator, requires_grad=True)
    hidden = hidden_source.unbind(-2)
    messages = message_source.unbind(-2)
    forget_logits = tuple(torch.randn(shape, device="cuda", generator=generator, requires_grad=True) for _ in range(3))
    gain_logits = tuple(torch.randn(shape, device="cuda", generator=generator, requires_grad=True) for _ in range(3))
    cotangents = tuple(torch.randn(shape, device="cuda", generator=generator) for _ in range(3))
    assert all(value.stride(-1) == 1 and not value.is_contiguous() for value in (*hidden, *messages))
    assert all(value.is_contiguous() for value in (*forget_logits, *gain_logits, *cotangents))

    inputs = (hidden_source, message_source, *forget_logits, *gain_logits)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        outputs = tuple(
            inkling2_message_gate_mix(hidden[index], messages[index], forget_logits[index], gain_logits[index])
            for index in range(3)
        )
        actual_grads = torch.autograd.grad(outputs, inputs, cotangents)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="inkling2-message-gate-unbind-") as temporary:
        trace = Path(temporary) / "trace.json"
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = Counter(event["name"] for event in events if event.get("cat") == "kernel")
    forward = sum(count for name, count in kernels.items() if "inkling2_message_gate_mix_fwd_kernel" in name)
    backward = sum(count for name, count in kernels.items() if "inkling2_message_gate_mix_bwd_kernel" in name)
    assert (forward, backward) == (3, 3), kernels

    expected_hidden = hidden_source.detach().clone().requires_grad_()
    expected_messages = message_source.detach().clone().requires_grad_()
    expected_forget = tuple(value.detach().clone().requires_grad_() for value in forget_logits)
    expected_gain = tuple(value.detach().clone().requires_grad_() for value in gain_logits)
    expected_outputs = tuple(
        _reference((expected_hidden.unbind(-2)[index], expected_messages.unbind(-2)[index], expected_forget[index], expected_gain[index]))
        for index in range(3)
    )
    expected_inputs = (expected_hidden, expected_messages, *expected_forget, *expected_gain)
    expected_grads = torch.autograd.grad(expected_outputs, expected_inputs, cotangents)
    for actual, expected in zip(outputs, expected_outputs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=3e-6, atol=3e-6)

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
    for batch in (1, 8):
        record_check(checks, f"decoder_unbind_layout[{batch}]", lambda: _compare_unbound_layout(batch))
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
