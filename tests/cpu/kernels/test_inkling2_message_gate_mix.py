"""Inkling-2's final message-gate mix keeps its eager CPU path and exact first- and higher-order gradients."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.gated_residual import _message_gate_layout, inkling2_message_gate_mix


@pytest.mark.parametrize("shape", [(1, 1, 2304), (2, 7, 48)])
def test_cpu_fallback_matches_tanh_gated_mix_and_four_gradients(shape):
    torch.manual_seed(1701)
    actual_inputs = tuple(torch.randn(shape, requires_grad=True) for _ in range(4))
    expected_inputs = tuple(value.detach().clone().requires_grad_() for value in actual_inputs)
    cotangent = torch.randn(shape)

    actual = inkling2_message_gate_mix(*actual_inputs)
    expected = (1.0 - torch.tanh(expected_inputs[2])) * expected_inputs[0] + torch.tanh(expected_inputs[3]) * expected_inputs[1]
    actual_grads = torch.autograd.grad(actual, actual_inputs, cotangent, create_graph=True)
    expected_grads = torch.autograd.grad(expected, expected_inputs, cotangent, create_graph=True)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.0, atol=0.0)

    # Higher-order differentiation remains on eager autograd; the CUDA backward kernel is only first-order.
    actual_hvp = torch.autograd.grad(sum(grad.square().sum() for grad in actual_grads), actual_inputs)
    expected_hvp = torch.autograd.grad(sum(grad.square().sum() for grad in expected_grads), expected_inputs)
    for actual_grad, expected_grad in zip(actual_hvp, expected_hvp, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.0, atol=0.0)


def test_cpu_fallback_accepts_non_contiguous_tensors():
    base = tuple(torch.randn(3, 11, 32, requires_grad=True) for _ in range(4))
    values = tuple(value[..., ::2] for value in base)
    result = inkling2_message_gate_mix(*values)
    expected = (1.0 - torch.tanh(values[2])) * values[0] + torch.tanh(values[3]) * values[1]
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)
    grads = torch.autograd.grad(result.sum(), base)
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)


@pytest.mark.parametrize("batch", [1, 8])
def test_decoder_unbind_layout_is_supported_without_contiguous_copies(batch):
    sequence, hidden_size = 17, 2304
    hidden_source = torch.randn(batch, sequence, 3, hidden_size)
    message_source = torch.randn(batch, sequence, 4, hidden_size)
    hidden = hidden_source.unbind(-2)
    messages = message_source.unbind(-2)
    logits = tuple(torch.randn(batch, sequence, hidden_size) for _ in range(2))
    for value in (*hidden, *messages):
        assert value.stride(-1) == 1 and not value.is_contiguous()
        assert _message_gate_layout(value) is not None
    for value in logits:
        assert value.is_contiguous() and _message_gate_layout(value) is not None
    assert _message_gate_layout(hidden[0]) == (3 * hidden_size, sequence * 3 * hidden_size, sequence)
    assert _message_gate_layout(messages[0]) == (4 * hidden_size, sequence * 4 * hidden_size, sequence)
