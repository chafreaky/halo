import torch

from halo.models.attention import inkling2_relative_flex as kernel


def test_batch_uses_one_flex_call_and_matches_row_calls_including_bias_gradients(monkeypatch):
    batch, heads, kv_heads, length, width, extent = 2, 2, 1, 7, 4, 3
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3], [0, 1, 0, 1, 2, 3, 4]])
    padding_mask = torch.ones(batch, length, dtype=torch.long)
    padding_mask[1, :1] = 0
    calls = []

    def fake_flex(query, key, value, *, score_mod, **kwargs):
        bias = next(cell.cell_contents for cell in score_mod.__closure__ if isinstance(cell.cell_contents, torch.Tensor))
        calls.append((query.shape[0], query.shape[2]))
        output = query + value + key.mean(dim=1, keepdim=True) + bias.mean(dim=-1, keepdim=True)
        lse = query.float().mean(dim=-1) + bias.float().mean(dim=-1)
        return output, type("Aux", (), {"lse": lse})()

    monkeypatch.setattr(kernel, "_compiled_flex", fake_flex)
    monkeypatch.setattr(kernel, "_batched_block_mask", lambda *args: None)
    monkeypatch.setattr(kernel, "_row_block_masks", lambda *args: [None])

    def run(use_batch):
        torch.manual_seed(91)
        query = torch.randn(batch, heads, length, width, requires_grad=True)
        key = torch.randn(batch, kv_heads, length, width, requires_grad=True)
        value = torch.randn(batch, kv_heads, length, width, requires_grad=True)
        raw_bias = torch.randn(batch, length, heads, extent, requires_grad=True)
        bias = raw_bias.transpose(1, 2)
        sinks = torch.randn(batch, heads, length, 1, requires_grad=True)
        calls.clear()

        if use_batch:
            output, _ = kernel.inkling2_relative_flex_attention(
                torch.nn.Identity(),
                query,
                key,
                value,
                padding_mask,
                1.0,
                sliding_window=4,
                position_bias=bias,
                sinks=sinks,
                position_ids=positions,
            )
        else:
            outputs, normalizers = [], []
            for row in range(batch):
                block_mask = kernel._row_block_masks(
                    positions[row : row + 1], padding_mask[row : row + 1], 4, 1, length
                )[0]
                padding = max(kernel._MIN_ROW_LENGTH - length, 0)
                query_row, key_row, value_row = (
                    torch.nn.functional.pad(tensor[row : row + 1], (0, 0, 0, padding))
                    for tensor in (query, key, value)
                )
                bias_row = torch.nn.functional.pad(
                    bias[row : row + 1].transpose(1, 2), (0, 0, 0, 0, 0, padding)
                ).transpose(1, 2)
                row_output, aux = fake_flex(
                    query_row,
                    key_row,
                    value_row,
                    score_mod=kernel._relative_score_mod(bias_row),
                    block_mask=block_mask,
                    scale=1.0,
                    enable_gqa=True,
                    return_aux=None,
                    kernel_options=None,
                )
                outputs.append(row_output[:, :, :length])
                normalizers.append(aux.lse[:, :, :length])
            output = torch.cat(outputs)
            lse = torch.cat(normalizers)
            output = (output.float() * torch.sigmoid(lse - sinks.squeeze(-1).float()).unsqueeze(-1)).to(query.dtype)
            output = output.transpose(1, 2).contiguous()

        probe = torch.arange(output.numel(), dtype=output.dtype).reshape_as(output) / output.numel()
        gradients = torch.autograd.grad((output * probe).sum(), (query, key, value, raw_bias, sinks))
        return output.detach(), tuple(gradient.detach() for gradient in gradients), tuple(calls)

    actual, actual_grads, actual_calls = run(True)
    expected, expected_grads, expected_calls = run(False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    assert actual_calls == ((batch, kernel._MIN_ROW_LENGTH),)
    assert expected_calls == ((1, kernel._MIN_ROW_LENGTH),) * batch
