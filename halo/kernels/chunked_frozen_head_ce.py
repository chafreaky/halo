"""Token-chunked CE for a frozen output head.

The reference path materializes logits for at most ``chunk_size × vocab`` tokens at a time. Eligible CUDA BF16
calls use pinned Liger's CE kernel on each chunk and reduce the mutated gradient buffer's metrics in one bounded
Triton pass. Both paths preserve the low-precision head projection followed by fp32 softcapping.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import torch.nn.functional as F

from halo.env import env_flag


@functools.lru_cache(maxsize=1)
def _log_fused_epilogue():
    logging.getLogger(__name__).info("Using fused frozen-head gradient epilogue")


def _liger_cross_entropy_sum_inplace(
    logits: torch.Tensor, labels: torch.Tensor, *, softcap: float | None = None
) -> torch.Tensor:
    """Pinned Liger 0.8.4 CE kernel, sum reduction, mutating ``logits`` to its unnormalized CE gradient.

    The public Liger loss wrapper calls ``target_mask.sum().item()`` for each input chunk. We launch its pinned
    low-level CE operator directly instead: sum reduction needs no target count, so chunking does not synchronize
    the host. The caller applies the batch denominator only after the chunk sums and keeps the CE-buffer metrics' own
    normalization separate.
    """
    triton, max_fused_size, liger_cross_entropy_kernel = _liger_ce_ops()

    rows, vocab = logits.shape
    row_loss = torch.zeros((rows,), device=logits.device, dtype=logits.dtype)
    block_size = min(max_fused_size, triton.next_power_of_2(vocab))
    liger_cross_entropy_kernel[(rows,)](
        X_ptr=logits,
        X_stride=logits.stride(-2),
        Y_ptr=labels,
        Y_stride=labels.stride(-1),
        weight_ptr=None,
        loss_ptr=row_loss,
        z_loss_ptr=None,
        loss_stride=row_loss.stride(-1),
        token_accuracy_ptr=None,
        token_accuracy_stride=0,
        predicted_tokens_ptr=None,
        predicted_tokens_stride=0,
        n_cols=vocab,
        n_non_ignore=0,
        sum_non_ignore_weight=0.0,
        ignore_index=-100,
        weight_sum=0.0,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="sum",
        softcap=softcap,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=False,
        RETURN_PREDICTED_TOKENS=False,
        BLOCK_SIZE=block_size,
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=softcap is not None,
        HAS_GRADIENTS=True,
        num_warps=32,
    )
    return row_loss


@functools.lru_cache(maxsize=1)
def _liger_ce_ops():
    import triton  # noqa: PLC0415
    from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, liger_cross_entropy_kernel  # noqa: PLC0415

    return triton, MAX_FUSED_SIZE, liger_cross_entropy_kernel


class _LigerChunkedFrozenHeadCE(torch.autograd.Function):
    """Bounded frozen-head CE using Liger's pinned mutation and forward-precomputed unit-scale dX.

    The ordinary unit-upstream-scale backward only returns the saved dX. Arbitrary scales and create_graph requests
    use a differentiable bounded replay. Forward reuses each chunk’s projected logits to compute its input
    gradient, applying the loss denominator before the BF16 cast and input-gradient GEMM.
    """

    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size, softcap, use_sum_reduction, loss_denominator):
        if hidden.ndim != 3 or labels.shape != hidden.shape[:2]:
            raise ValueError("expected hidden [batch, sequence, hidden] and labels [batch, sequence]")
        if weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
            raise ValueError("head weight must have shape [vocab, hidden]")
        if hidden.device != weight.device or hidden.device != labels.device:
            raise ValueError("hidden, weight and labels must be on the same device")
        from halo.kernels.frozen_fp8_linear import get_fp8_weight_meta  # noqa: PLC0415

        fp8_meta = get_fp8_weight_meta(weight)
        is_fp8_weight = fp8_meta is not None
        if hidden.dtype != weight.dtype and not (is_fp8_weight and hidden.dtype == torch.bfloat16):
            raise ValueError("hidden and frozen head must have the same projection dtype")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if softcap is None or softcap <= 0:
            raise ValueError("softcap must be positive")
        fuse_epilogue = env_flag("HALO_INKLING_FROZEN_HEAD_FUSED_EPILOGUE", True)
        if fuse_epilogue:
            _log_fused_epilogue()
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_labels = labels.reshape(-1)
        valid = flat_labels != -100
        valid_count = valid.sum(dtype=torch.float32)
        denominator = (
            valid_count
            if loss_denominator is None
            else torch.as_tensor(loss_denominator, device=hidden.device, dtype=torch.float32)
        )
        normalization_scale = torch.ones_like(denominator) / denominator
        metric_divisor = valid_count.clamp_min(1.0) if not use_sum_reduction else torch.ones_like(valid_count)
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        entropy_sum = loss_sum.clone()
        correct_sum = loss_sum.clone()
        count = loss_sum.clone()
        grad_hidden = torch.empty_like(hidden).reshape(-1, hidden.shape[-1])
        import triton  # noqa: PLC0415
        from halo.kernels.chunked_frozen_head_metrics import (  # noqa: PLC0415
            METRIC_BLOCK_V,
            fused_softcap_ce_fp8_kernel,
            mutated_gradient_metrics_kernel,
            quant_row_fp8_pad_from_scale_kernel,
            softcap_bf16_to_fp32_kernel,
        )

        vocab = weight.shape[0]
        use_fused_fp8_ce = is_fp8_weight and fuse_epilogue
        eff_chunk_size = max(chunk_size, 1024) if use_fused_fp8_ce else chunk_size
        eff_chunk_size = min(eff_chunk_size, flat_hidden.shape[0])
        if is_fp8_weight:
            from halo.kernels.grouped_mm_fp8_sm120 import quant_row_fp8  # noqa: PLC0415

            w_fp8_pad, w_fp8_t, w_scale_out, w_scale_in = fp8_meta
            vocab_pad = w_fp8_pad.shape[0]
            buf_rows = ((eff_chunk_size + 15) // 16) * 16
            dl_fp8_buf = torch.empty((buf_rows, vocab_pad), device=hidden.device, dtype=torch.float8_e4m3fn)
            dl_s_buf = torch.empty((buf_rows,), device=hidden.device, dtype=torch.float32)
            q_block_v = 2048
            q_grid_v = triton.cdiv(vocab_pad, q_block_v)
        else:
            dl_s_buf = loss_sum

        if not use_fused_fp8_ce:
            logits_buf = torch.empty((eff_chunk_size, vocab), device=hidden.device, dtype=torch.float32)
            tanh_buf = torch.empty((eff_chunk_size, vocab), device=hidden.device, dtype=torch.bfloat16)
        inv_softcap = 1.0 / float(softcap)
        softcap_f = float(softcap)
        sc_block_v = 2048
        sc_grid_v = triton.cdiv(vocab, sc_block_v)

        for start in range(0, flat_hidden.shape[0], eff_chunk_size):
            end = min(start + eff_chunk_size, flat_hidden.shape[0])
            m_chunk = end - start
            y = flat_labels[start:end].contiguous()
            mask = y != -100
            # Preserve Inkling's low-precision linear output followed by its fp32 final-logit softcap.
            if is_fp8_weight:
                h_chunk = flat_hidden[start:end]
                pad_m = (16 - (m_chunk % 16)) % 16
                if pad_m:
                    h_chunk = F.pad(h_chunk, (0, 0, 0, pad_m))
                h_fp8, h_s = quant_row_fp8(h_chunk)
                logits_bf16 = torch._scaled_mm(
                    h_fp8, w_fp8_pad.t(), scale_a=h_s.unsqueeze(1), scale_b=w_scale_out, out_dtype=torch.bfloat16
                )[:m_chunk]
            else:
                logits_bf16 = F.linear(flat_hidden[start:end], weight)

            if use_fused_fp8_ce:
                pad_m = (16 - (m_chunk % 16)) % 16
                m_pad = m_chunk + pad_m
                dl_fp8 = dl_fp8_buf[:m_pad]
                dl_s = dl_s_buf[:m_pad]
                row_loss = torch.empty((m_chunk,), device=hidden.device, dtype=torch.float32)
                row_entropy = torch.empty((m_chunk,), device=hidden.device, dtype=torch.float32)
                row_prediction = torch.empty((m_chunk,), device=hidden.device, dtype=torch.int32)
                fused_softcap_ce_fp8_kernel[(m_chunk,)](
                    logits_bf16,
                    y,
                    dl_fp8,
                    dl_s,
                    row_loss,
                    row_entropy,
                    row_prediction,
                    metric_divisor,
                    normalization_scale,
                    logits_bf16.stride(0),
                    vocab=vocab,
                    vocab_pad=vocab_pad,
                    softcap=softcap_f,
                    inv_softcap=inv_softcap,
                    BLOCK_V=METRIC_BLOCK_V,
                    num_warps=8,
                )
                loss_sum.add_(row_loss.sum())
                entropy_sum.add_((row_entropy * mask).sum())
                correct_sum.add_(((row_prediction == y) & mask).sum())
                count.add_(mask.sum())
                if pad_m:
                    dl_fp8[m_chunk:m_pad].zero_()
                    dl_s[m_chunk:m_pad].fill_(1.0)
                grad_hidden[start:end] = torch._scaled_mm(
                    dl_fp8, w_fp8_t.t(), scale_a=dl_s.unsqueeze(1), scale_b=w_scale_in, out_dtype=torch.bfloat16
                )[:m_chunk].to(hidden.dtype)
                continue

            logits = logits_buf[:m_chunk]
            tanh_values = tanh_buf[:m_chunk]
            softcap_bf16_to_fp32_kernel[(m_chunk, sc_grid_v)](
                logits_bf16,
                logits,
                tanh_values,
                logits_bf16.stride(0),
                vocab=vocab,
                softcap=softcap_f,
                inv_softcap=inv_softcap,
                BLOCK_V=sc_block_v,
                num_warps=4,
            )

            row_loss = _liger_cross_entropy_sum_inplace(logits, y)
            loss_sum.add_(row_loss.sum())

            row_entropy = torch.empty((m_chunk,), device=hidden.device, dtype=torch.float32)
            row_prediction = torch.empty((m_chunk,), device=hidden.device, dtype=torch.int32)
            track_scale = is_fp8_weight and fuse_epilogue
            mutated_gradient_metrics_kernel[(m_chunk,)](
                logits,
                y,
                row_entropy,
                row_prediction,
                metric_divisor,
                tanh_values,
                normalization_scale,
                dl_s_buf,
                vocab,
                BLOCK_V=METRIC_BLOCK_V,
                FUSE_EPILOGUE=fuse_epilogue,
                TRACK_SCALE=track_scale,
                num_warps=4,
            )
            entropy_sum.add_((row_entropy * mask).sum())
            correct_sum.add_(((row_prediction == y) & mask).sum())
            count.add_(mask.sum())

            # The CE kernel left sum-reduction dCE/dsoftcapped-logit in logits. Use that same buffer for dX before
            # any metric-only normalization; tanh_values retains the softcap derivative from this first projection.
            if not fuse_epilogue:
                tanh_f = tanh_values.float()
                tanh_f.square_().neg_().add_(1.0)
                logits.mul_(tanh_f)
                logits.masked_fill_(~mask[:, None], 0.0)
                logits.mul_(normalization_scale)
            if is_fp8_weight:
                pad_m = (16 - (m_chunk % 16)) % 16
                m_pad = m_chunk + pad_m
                dl_fp8 = dl_fp8_buf[:m_pad]
                dl_s = dl_s_buf[:m_pad]
                if not track_scale:
                    dl_s[:m_chunk] = (logits.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
                quant_row_fp8_pad_from_scale_kernel[(m_chunk, q_grid_v)](
                    logits, dl_fp8, dl_s, vocab=vocab, vocab_pad=vocab_pad, BLOCK_V=q_block_v, num_warps=4
                )
                if pad_m:
                    dl_fp8[m_chunk:m_pad].zero_()
                    dl_s[m_chunk:m_pad].fill_(1.0)
                grad_hidden[start:end] = torch._scaled_mm(
                    dl_fp8, w_fp8_t.t(), scale_a=dl_s.unsqueeze(1), scale_b=w_scale_in, out_dtype=torch.bfloat16
                )[:m_chunk].to(hidden.dtype)
            else:
                grad_hidden[start:end] = F.linear(logits.to(weight.dtype), weight.t()).to(hidden.dtype)

        ctx.save_for_backward(hidden, weight, labels, grad_hidden.view_as(hidden), denominator)
        ctx.chunk_size = int(chunk_size)
        ctx.softcap = float(softcap)
        ctx.mark_non_differentiable(entropy_sum, correct_sum, count)
        return loss_sum / denominator, entropy_sum, correct_sum, count

    @staticmethod
    def backward(ctx, grad_loss, grad_entropy, grad_correct, grad_count):
        hidden, weight, labels, precomputed_grad_hidden, denominator = ctx.saved_tensors
        if not ctx.needs_input_grad[0] or grad_loss is None:
            grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
            return grad_hidden, None, None, None, None, None, None

        # Keep differentiable replay for create_graph users. Otherwise the common unit-scale case returns the
        # forward-precomputed, already-normalized dX without a backward projection. The scalar item() check is one
        # per step, not one per chunk.
        if not torch.is_grad_enabled() and (
            (grad_loss.is_cuda and torch.cuda.is_current_stream_capturing())
            or float(grad_loss.detach().item()) == 1.0
        ):
            return precomputed_grad_hidden, None, None, None, None, None, None

        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_labels = labels.reshape(-1)
        grad_hidden = torch.empty_like(flat_hidden)
        for start in range(0, flat_hidden.shape[0], ctx.chunk_size):
            end = min(start + ctx.chunk_size, flat_hidden.shape[0])
            y = flat_labels[start:end]
            mask = y != -100

            # Pure PyTorch fallback retains the existing arbitrary-scale and higher-order behavior.
            logits = F.linear(flat_hidden[start:end], weight).float()
            tanh = torch.tanh(logits / ctx.softcap)
            logits = tanh * ctx.softcap
            grad_logits = torch.softmax(logits, dim=-1)
            safe_y = y.masked_fill(~mask, 0)
            grad_logits = grad_logits.scatter_add(1, safe_y[:, None], -mask.float()[:, None])
            grad_logits.masked_fill_(~mask[:, None], 0.0)
            grad_logits.mul_(1.0 - tanh.square())
            # Match the old ordering: external loss scale, then BF16 cast, then hidden-gradient GEMM.
            scaled_grad_loss = grad_loss.float() / denominator
            grad_logits = (grad_logits * scaled_grad_loss).to(weight.dtype)
            grad_hidden[start:end] = F.linear(grad_logits, weight.t()).to(hidden.dtype)
        return grad_hidden.view_as(hidden), None, None, None, None, None, None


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
    chunk_size: int | None = None,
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
    if chunk_size is None:
        chunk_size = int(os.environ.get("HALO_INKLING_HEAD_CHUNK_SIZE", "256"))
    if metric_semantics not in ("true", "liger_mutated_input"):
        raise ValueError("metric_semantics must be 'true' or 'liger_mutated_input'")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    if shift_labels:
        hidden, labels = hidden[:, :-1], labels[:, 1:]
    from halo.kernels.frozen_fp8_linear import get_fp8_weight_meta  # noqa: PLC0415

    use_liger = (
        hidden.device.type == "cuda"
        and hidden.dtype == torch.bfloat16
        and (weight.dtype == torch.bfloat16 or get_fp8_weight_meta(weight) is not None)
        and softcap is not None
        and metric_semantics == "liger_mutated_input"
    )
    if use_liger:
        try:
            _liger_ce_ops()
        except ImportError:
            use_liger = False
    custom_function = _LigerChunkedFrozenHeadCE if use_liger else _ChunkedFrozenHeadCE
    if custom_function is _LigerChunkedFrozenHeadCE:
        if reduction == "sum":
            loss_denominator = 1.0
        elif num_items_in_batch is not None:
            loss_denominator = torch.as_tensor(num_items_in_batch, device=hidden.device, dtype=torch.float32)
        else:
            loss_denominator = None
        loss_sum, entropy_sum, correct_sum, count = custom_function.apply(
            hidden, weight, labels, chunk_size, softcap, num_items_in_batch is not None, loss_denominator
        )
        loss = loss_sum
    else:
        loss_sum, entropy_sum, correct_sum, count = custom_function.apply(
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
