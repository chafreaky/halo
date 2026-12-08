import pytest
import torch
import torch.nn.functional as F

from halo.kernels.chunked_frozen_head_ce import chunked_frozen_head_cross_entropy


def _eager(hidden, weight, labels, *, softcap, reduction, denominator=None, shift=False):
    if shift:
        hidden, labels = hidden[:, :-1], labels[:, 1:]
    logits = F.linear(hidden, weight).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)
    nll = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
    count = (flat_labels != -100).sum()
    loss = nll / (denominator if denominator is not None else count) if reduction == "mean" else nll
    log_probs = flat_logits.log_softmax(dim=-1)
    probs = log_probs.exp()
    valid = flat_labels != -100
    entropy = -(probs * log_probs).sum(-1)[valid].mean() if valid.any() else nll.new_zeros(())
    accuracy = (
        (flat_logits.argmax(-1)[valid] == flat_labels[valid]).float().mean() if valid.any() else nll.new_zeros(())
    )
    return loss, entropy, accuracy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_loss_metrics_and_frozen_hidden_gradient_match_eager(dtype, softcap):
    torch.manual_seed(812)
    hidden = torch.randn(2, 7, 19, dtype=dtype, requires_grad=True)
    weight = torch.randn(43, 19, dtype=dtype) * 0.2
    labels = torch.randint(0, 43, (2, 7))
    labels[0, 2] = -100
    labels[1, 5:] = -100
    actual = chunked_frozen_head_cross_entropy(hidden, weight, labels, chunk_size=3, softcap=softcap, reduction="mean")
    expected = _eager(hidden, weight, labels, softcap=softcap, reduction="mean")
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-5)
    actual[0].backward()
    actual_grad = hidden.grad.clone()

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref = _eager(ref_hidden, weight, labels, softcap=softcap, reduction="mean")[0]
    ref.backward()
    torch.testing.assert_close(actual_grad, ref_hidden.grad, rtol=4e-5, atol=4e-5)


def test_shifted_labels_and_explicit_num_items_normalization():
    torch.manual_seed(19)
    hidden = torch.randn(2, 6, 11, requires_grad=True)
    weight = torch.randn(31, 11)
    labels = torch.randint(0, 31, (2, 6))
    labels[:, 2] = -100
    actual = chunked_frozen_head_cross_entropy(
        hidden,
        weight,
        labels,
        chunk_size=2,
        softcap=30.0,
        shift_labels=True,
        reduction="mean",
        num_items_in_batch=9,
    )
    expected = _eager(hidden, weight, labels, softcap=30.0, reduction="mean", denominator=9, shift=True)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_sum_and_all_ignored_match_torch_reduction_semantics():
    hidden = torch.randn(1, 4, 8, requires_grad=True)
    weight = torch.randn(13, 8)
    labels = torch.full((1, 4), -100)
    summed = chunked_frozen_head_cross_entropy(hidden, weight, labels, reduction="sum")
    assert summed[0].item() == 0.0
    summed[0].backward()
    assert torch.count_nonzero(hidden.grad) == 0
    assert torch.isnan(chunked_frozen_head_cross_entropy(hidden, weight, labels, reduction="mean")[0])
    explicit = chunked_frozen_head_cross_entropy(hidden, weight, labels, reduction="mean", num_items_in_batch=4)
    assert explicit[0].item() == 0.0


def test_argmax_ties_choose_earliest_vocabulary_id():
    hidden = torch.zeros(1, 2, 3)
    weight = torch.zeros(5, 3)
    labels = torch.tensor([[0, 2]])
    _, _, accuracy = chunked_frozen_head_cross_entropy(hidden, weight, labels, chunk_size=1)
    assert accuracy.item() == 0.5


@pytest.mark.parametrize("num_items", [None, 8])
def test_liger_mutated_input_metrics_match_ce_gradient_buffer(num_items):
    torch.manual_seed(4)
    hidden = torch.randn(2, 5, 9, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(29, 9, dtype=torch.bfloat16) * 0.15
    labels = torch.randint(0, 29, (2, 5))
    labels[0, 1] = -100
    logits = F.linear(hidden, weight).float()
    logits = torch.tanh(logits / 30.0) * 30.0
    flat_labels = labels[:, 1:].reshape(-1)
    flat_logits = logits[:, :-1].reshape(-1, 29)
    valid = flat_labels != -100
    denominator = int(valid.sum()) if num_items is None else num_items
    expected_loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum") / denominator
    dlogits = flat_logits.softmax(-1)
    dlogits = dlogits.clone()
    dlogits.scatter_add_(1, flat_labels.masked_fill(~valid, 0)[:, None], -valid.float()[:, None])
    if num_items is None:
        dlogits /= int(valid.sum())
    dlogits[~valid] = 0
    expected_entropy = -(dlogits.softmax(-1) * dlogits.log_softmax(-1)).sum(-1)[valid].mean()
    expected_accuracy = (dlogits.argmax(-1)[valid] == flat_labels[valid]).float().mean()

    loss, entropy, accuracy = chunked_frozen_head_cross_entropy(
        hidden,
        weight,
        labels,
        chunk_size=2,
        softcap=30.0,
        shift_labels=True,
        num_items_in_batch=num_items,
        metric_semantics="liger_mutated_input",
    )
    torch.testing.assert_close(loss, expected_loss, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(entropy, expected_entropy, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(accuracy, expected_accuracy)
