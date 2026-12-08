"""One-GPU correctness preflight for chunked Inkling frozen-head CE (not a benchmark)."""

import logging

import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss

from halo.kernels.chunked_frozen_head_ce import chunked_frozen_head_cross_entropy

logger = logging.getLogger(__name__)


def _reference(hidden, weight, labels, num_items):
    logits = F.linear(hidden, weight).float()
    logits = torch.tanh(logits / 30.0) * 30.0
    logits_before_loss = logits.detach().clone()
    # Pinned ForCausalLMLoss pads labels, shifts them, then views the original
    # contiguous [B,S,V] plane. Slicing then reshaping would copy for B>1 and
    # hide Liger's in-place mutation from the returned logits.
    shift_labels = F.pad(labels, (0, 1), value=-100)[:, 1:].contiguous()
    flat_logits = logits.view(-1, weight.shape[0])
    flat_labels = shift_labels.view(-1)
    reduction = "mean" if num_items is None else "sum"
    loss = LigerCrossEntropyLoss(ignore_index=-100, reduction=reduction)(flat_logits, flat_labels)
    if num_items is not None:
        loss = loss / num_items
    # Liger mutates this fp32 input to the upstream CE input gradient during
    # forward. This is the buffer SFT's stock post-loss metrics actually read.
    post_loss_logits = logits.detach()[:, :-1].clone()
    mask = labels[:, 1:] != -100
    if torch.equal(post_loss_logits, logits_before_loss[:, :-1]):
        raise AssertionError("Liger CE did not mutate the original HF logits storage")
    if torch.count_nonzero(post_loss_logits[~mask]) != 0:
        raise AssertionError("Liger CE did not zero ignored rows in the mutated logits buffer")
    metric_log_probs = post_loss_logits.reshape(-1, weight.shape[0]).log_softmax(-1)
    metric_probs = metric_log_probs.exp()
    flat_mask = mask.reshape(-1)
    flat_targets = labels[:, 1:].reshape(-1)
    entropy = -(metric_probs * metric_log_probs).sum(-1)[flat_mask].mean()
    accuracy = (
        (post_loss_logits.reshape(-1, weight.shape[0]).argmax(-1)[flat_mask] == flat_targets[flat_mask]).float().mean()
    )
    return loss, entropy, accuracy


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; this preflight does not fall back to CPU")
    device = torch.device("cuda")
    torch.manual_seed(20261208)
    torch.cuda.manual_seed_all(20261208)
    sequence, hidden_size, vocab_size = 31, 256, 8192
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    for batch in (1, 2):
        base_hidden = torch.randn(batch, sequence, hidden_size, device=device, dtype=torch.bfloat16)
        labels = torch.randint(0, vocab_size, (batch, sequence), device=device)
        labels[0, 3] = -100
        if batch > 1:
            labels[1, 12:17] = -100
        for normalizer, scale in ((None, 1.0), (53, 1.0), (53, 0.37)):
            num_items = None if normalizer is None else torch.tensor(normalizer, device=device)
            ref_hidden = base_hidden.detach().clone().requires_grad_(True)
            ref_loss, ref_entropy, ref_accuracy = _reference(ref_hidden, weight, labels, num_items)
            (ref_loss*scale).backward()
            ref_grad = ref_hidden.grad.detach().clone()

            chunk_hidden = base_hidden.detach().clone().requires_grad_(True)
            loss, entropy, accuracy = chunked_frozen_head_cross_entropy(
                chunk_hidden,
                weight,
                labels,
                chunk_size=7,
                softcap=30.0,
                shift_labels=True,
                num_items_in_batch=num_items,
                metric_semantics="liger_mutated_input",
            )
            (loss*scale).backward()
            torch.cuda.synchronize()

            torch.testing.assert_close(loss, ref_loss, rtol=3e-5, atol=3e-5)
            torch.testing.assert_close(entropy, ref_entropy, rtol=5e-4, atol=5e-4)
            torch.testing.assert_close(accuracy, ref_accuracy, rtol=0, atol=0)
            torch.testing.assert_close(chunk_hidden.grad, ref_grad, rtol=8e-4, atol=8e-4)
            logger.info(
                f"batch={batch} num_items={normalizer} loss={float(loss):.8f} "
                f"entropy={float(entropy):.8f} accuracy={float(accuracy):.8f} "
                f"hidden_grad_max_abs={float((chunk_hidden.grad - ref_grad).abs().max()):.8g} PASS"
            )


    h = base_hidden.detach().clone().requires_grad_(True)
    v = torch.randn_like(h)
    loss = chunked_frozen_head_cross_entropy(h, weight, labels, chunk_size=7, softcap=30., shift_labels=True, metric_semantics="liger_mutated_input")[0]
    first, = torch.autograd.grad(loss, h, create_graph=True)
    second, = torch.autograd.grad((first * v).sum(), h)
    h_ref = base_hidden.detach().clone().requires_grad_(True)
    logits = 30.*torch.tanh(F.linear(h_ref, weight).float()/30.)
    eager = F.cross_entropy(logits[:, :-1].reshape(-1, weight.shape[0]), labels[:, 1:].reshape(-1))
    ref_first, = torch.autograd.grad(eager, h_ref, create_graph=True)
    ref_second, = torch.autograd.grad((ref_first*v).sum(), h_ref)
    torch.testing.assert_close(second, ref_second, rtol=0.02, atol=8e-5)
    print("CUDA parity passed for implicit and explicit denominators, unit and nonunit gradients, and a second derivative.",flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
