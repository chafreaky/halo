"""Token-chunked CE for a frozen output head.

The primitive materializes logits for at most ``chunk_size × vocab`` tokens at a
time and recomputes them in backward. It deliberately uses ``F.linear`` in the
head's dtype, followed by fp32 conversion and softcapping, matching native
low-precision output projections before the model's fp32 loss path.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class _ChunkedFrozenHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size, softcap, metric_semantics, use_sum_reduction):
        if hidden.ndim != 3 or labels.shape != hidden.shape[:2]:
            raise ValueError("expected hidden [batch, sequence, hidden] and labels [batch, sequence]")
        if weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
            raise ValueError("head weight must have shape [vocab, hidden]")
        if hidden.device != weight.device or hidden.device != labels.device:
            raise ValueError("hidden, weight and labels must be on the same device")
        if hidden.dtype != weight.dtype:
            raise ValueError("hidden and frozen head must have the same projection dtype")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if softcap is not None and softcap <= 0:
            raise ValueError("softcap must be positive")

        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_labels = labels.reshape(-1)
        valid = flat_labels != -100
        valid_count = valid.sum().float()
        if hidden.device.type == "cpu" and bool(
            ((flat_labels[valid] < 0) | (flat_labels[valid] >= weight.shape[0])).any()
        ):
            raise ValueError("non-ignored label outside output vocabulary")

        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        entropy_sum = loss_sum.clone()
        correct_sum = loss_sum.clone()
        count = loss_sum.clone()
        for start in range(0, flat_hidden.shape[0], chunk_size):
            end = min(start + chunk_size, flat_hidden.shape[0])
            y = flat_labels[start:end]
            mask = y != -100
            logits = F.linear(flat_hidden[start:end], weight).float()
            if softcap is not None:
                logits = torch.tanh(logits / softcap) * softcap
            log_z = torch.logsumexp(logits, dim=-1)
            safe_y = y.masked_fill(~mask, 0)
            nll = log_z - logits.gather(-1, safe_y[:, None]).squeeze(-1)
            log_probs = logits - log_z[:, None]
            probs = log_probs.exp()
            if metric_semantics == "true":
                metric_logits = logits
            else:
                # The pinned Liger CE mutates its fp32 input to d(loss)/d(logits).
                # Its input is already softcapped, so this omits the cap derivative.
                # With num_items_in_batch it uses sum reduction and scales only
                # the scalar loss after this mutation.
                metric_logits = probs.clone()
                metric_logits.scatter_add_(1, safe_y[:, None], -mask.float()[:, None])
                if not use_sum_reduction:
                    metric_logits.div_(valid_count)
                metric_logits.masked_fill_(~mask[:, None], 0.0)
            metric_log_probs = metric_logits.log_softmax(dim=-1)
            metric_probs = metric_log_probs.exp()
            entropy = -(metric_probs * metric_log_probs).sum(dim=-1)
            predicted = metric_logits.argmax(dim=-1)  # torch.argmax returns the earliest tied index.
            loss_sum += (nll * mask).sum()
            entropy_sum += (entropy * mask).sum()
            correct_sum += ((predicted == y) & mask).sum().float()
            count += mask.sum().float()

        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_size = int(chunk_size)
        ctx.softcap = softcap
        ctx.metric_semantics = metric_semantics
        return loss_sum, entropy_sum, correct_sum, count

    @staticmethod
    def backward(ctx, grad_loss, grad_entropy, grad_correct, grad_count):
        hidden, weight, labels = ctx.saved_tensors
        if not ctx.needs_input_grad[0] or grad_loss is None:
            return torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None, None, None, None, None, None, None
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_labels = labels.reshape(-1)
        grad_hidden = torch.zeros_like(flat_hidden)
        for start in range(0, flat_hidden.shape[0], ctx.chunk_size):
            end = min(start + ctx.chunk_size, flat_hidden.shape[0])
            y = flat_labels[start:end]
            mask = y != -100
            x = flat_hidden[start:end]
            logits = F.linear(x, weight).float()
            if ctx.softcap is None:
                tanh = None
            else:
                tanh = torch.tanh(logits / ctx.softcap)
                logits = tanh * ctx.softcap
            probs = torch.softmax(logits, dim=-1)
            safe_y = y.masked_fill(~mask, 0)
            probs.scatter_add_(1, safe_y[:, None], -mask.float()[:, None])
            probs.masked_fill_(~mask[:, None], 0.0)
            if tanh is not None:
                probs.mul_(1.0 - tanh.square())
            # The eager path casts through the low precision output projection's
            # gradient dtype before its input-gradient GEMM.
            grad_logits = (probs * grad_loss.float()).to(weight.dtype)
            grad_hidden[start:end] = F.linear(grad_logits, weight.t()).to(hidden.dtype)
        return grad_hidden.view_as(hidden), None, None, None, None, None, None


def chunked_frozen_head_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 128,
    softcap: float | None = None,
    reduction: str = "mean",
    num_items_in_batch: int | torch.Tensor | None = None,
    shift_labels: bool = False,
    metric_semantics: str = "true",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss, mean_entropy, mean_accuracy)`` without retaining full logits.

    ``shift_labels=True`` applies causal-LM alignment (hidden positions ``[:-1]``
    predict labels ``[1:]``). ``num_items_in_batch`` explicitly overrides the
    mean denominator, as in Trainer's summed-loss normalization. An implicit
    mean over all-ignored targets follows PyTorch CE and is NaN; an explicit
    positive denominator yields zero. Metrics average only non-ignored targets.
    """
    if metric_semantics not in ("true", "liger_mutated_input"):
        raise ValueError("metric_semantics must be 'true' or 'liger_mutated_input'")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    if shift_labels:
        hidden, labels = hidden[:, :-1], labels[:, 1:]
    loss_sum, entropy_sum, correct_sum, count = _ChunkedFrozenHeadCE.apply(
        hidden, weight, labels, chunk_size, softcap, metric_semantics, num_items_in_batch is not None
    )
    if reduction == "sum":
        loss = loss_sum
    elif num_items_in_batch is not None:
        denominator = torch.as_tensor(num_items_in_batch, device=loss_sum.device, dtype=loss_sum.dtype)
        loss = loss_sum / denominator
    else:
        loss = loss_sum / count
    metrics_denominator = count.clamp_min(1.0)
    return loss, entropy_sum / metrics_denominator, correct_sum / metrics_denominator
