"""CPU fake-Flex regression for the per-row split backward in Inkling's relative attention."""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from halo.models.attention import inkling2_relative_flex as kernel


def _autograd_counts(function):
    seen, stack, counts = set(), [function], {}
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        name = type(node).__name__
        counts[name] = counts.get(name, 0) + 1
        stack.extend(next_node for next_node, _ in node.next_functions)
    return counts


@pytest.mark.parametrize("transposed_bias", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_batched_split_matches_row_slices_and_reduces_backward_ops(batch, transposed_bias, monkeypatch):
    torch.manual_seed(17 + batch + transposed_bias)
    length, heads, width, extent = 5, 2, 4, 3
    positions = torch.arange(length).expand(batch, -1)
    monkeypatch.setattr(kernel, "_row_block_masks", lambda *args: [None] * batch)

    def fake_flex(query, key, value, *, score_mod, **kwargs):
        bias = next(
            cell.cell_contents for cell in score_mod.__closure__ if isinstance(cell.cell_contents, torch.Tensor)
        )
        fake_flex.calls.append(
            tuple((tensor.shape, tensor.stride(), tensor.dtype) for tensor in (query, key, value, bias))
        )
        output = query + value + key.mean(dim=1, keepdim=True) + bias.mean(dim=-1, keepdim=True)
        lse = query.float().mean(dim=-1) + bias.float().mean(dim=-1)
        return output, type("Aux", (), {"lse": lse})()

    fake_flex.calls = []
    monkeypatch.setattr(kernel, "_compiled_flex", fake_flex)

    def run(reference_slices):
        query = torch.randn(batch, heads, length, width, requires_grad=True)
        key = torch.randn(batch, heads, length, width, requires_grad=True)
        value = torch.randn(batch, heads, length, width, requires_grad=True)
        raw_bias = torch.randn(
            (batch, length, heads, extent) if transposed_bias else (batch, heads, length, extent), requires_grad=True
        )
        bias = raw_bias.transpose(1, 2) if transposed_bias else raw_bias
        sinks = torch.randn(batch, heads, length, 1, requires_grad=True)
        fake_flex.calls = []
        if reference_slices:
            padding = max(kernel._MIN_ROW_LENGTH - length, 0)
            query_padded, key_padded, value_padded = (
                torch.nn.functional.pad(tensor, (0, 0, 0, padding)) for tensor in (query, key, value)
            )
            bias_padded = torch.nn.functional.pad(bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(1, 2)
            outputs, lses = [], []
            for row in range(batch):
                q, k, v, b = (
                    tensor[row : row + 1] for tensor in (query_padded, key_padded, value_padded, bias_padded)
                )
                output, aux = fake_flex(
                    q,
                    k,
                    v,
                    score_mod=kernel._relative_score_mod(b),
                    block_mask=None,
                    scale=1.0,
                    enable_gqa=False,
                    return_aux=None,
                    kernel_options=None,
                )
                outputs.append(output)
                lses.append(aux.lse)
            output = torch.cat(outputs)[:, :, :length]
            lse = torch.cat(lses)[:, :, :length]
            result = (output.float() * torch.sigmoid(lse - sinks.squeeze(-1).float()).unsqueeze(-1)).to(query.dtype)
            result = result.transpose(1, 2).contiguous()
        else:
            result, _ = kernel.inkling2_relative_flex_attention(
                torch.nn.Identity(),
                query,
                key,
                value,
                None,
                1.0,
                position_bias=bias,
                sinks=sinks,
                position_ids=positions,
            )

        loss = result.square().sum()
        with profile(activities=[ProfilerActivity.CPU]) as profiler:
            loss.backward()
        operation_counts = {event.key: event.count for event in profiler.key_averages()}
        return (
            result.detach(),
            (query.grad, key.grad, value.grad, raw_bias.grad, sinks.grad),
            loss.grad_fn,
            {name: operation_counts.get(name, 0) for name in ("aten::slice_backward", "aten::add_")},
            fake_flex.calls,
        )

    torch.manual_seed(111 + batch + transposed_bias)
    actual, actual_grads, actual_graph, actual_ops, actual_calls = run(False)
    torch.manual_seed(111 + batch + transposed_bias)
    expected, expected_grads, expected_graph, expected_ops, expected_calls = run(True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    assert actual_calls == expected_calls
    assert all(signature[0][0] == (1, heads, kernel._MIN_ROW_LENGTH, width) for signature in actual_calls)

    actual_nodes, expected_nodes = _autograd_counts(actual_graph), _autograd_counts(expected_graph)
    if batch == 1:
        assert actual_nodes == expected_nodes  # singleton keeps the existing row-slice path
        assert actual_ops == expected_ops
    else:
        assert actual_nodes.get("SplitBackward0", 0) >= 4
        assert expected_nodes["SliceBackward0"] - actual_nodes["SliceBackward0"] == 4 * batch
        assert expected_ops["aten::slice_backward"] - actual_ops["aten::slice_backward"] == 4 * batch
        assert actual_ops["aten::add_"] < expected_ops["aten::add_"]

    with torch.no_grad():
        output, _ = kernel.inkling2_relative_flex_attention(
            torch.nn.Identity(),
            torch.randn(batch, heads, length, width, requires_grad=True),
            torch.randn(batch, heads, length, width, requires_grad=True),
            torch.randn(batch, heads, length, width, requires_grad=True),
            None,
            1.0,
            position_bias=(
                torch.randn(batch, length, heads, extent).transpose(1, 2)
                if transposed_bias
                else torch.randn(batch, heads, length, extent)
            ),
            sinks=torch.randn(batch, heads, length, 1, requires_grad=True),
            position_ids=positions,
        )
    assert not output.requires_grad
