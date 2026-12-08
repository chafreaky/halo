"""Compare the original frozen-head epilogue with its fused Triton variant on the official Inkling 2 Mini shape."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from halo.kernels.chunked_frozen_head_metrics import METRIC_BLOCK_V, mutated_gradient_metrics_kernel


def _run(gradient, tanh_values, labels, divisor, normalization_scale, weight, fused):
    rows, vocab = gradient.shape
    entropy = torch.empty((rows,), device=gradient.device, dtype=torch.float32)
    prediction = torch.empty((rows,), device=gradient.device, dtype=torch.int32)
    mutated_gradient_metrics_kernel[(rows,)](
        gradient,
        labels,
        entropy,
        prediction,
        divisor,
        tanh_values,
        normalization_scale,
        vocab,
        BLOCK_V=METRIC_BLOCK_V,
        FUSE_EPILOGUE=fused,
        num_warps=4,
    )
    if not fused:
        tanh_values.square_().neg_().add_(1.0)
        gradient.mul_(tanh_values)
        gradient.masked_fill_((labels == -100)[:, None], 0.0)
        gradient.mul_(normalization_scale)
    hidden_gradient = F.linear(gradient.to(weight.dtype), weight.t())
    return entropy, prediction, gradient, hidden_gradient


def _assert_parity(gradient, tanh_values, labels, divisor, normalization_scale, weight):
    baseline = _run(gradient.clone(), tanh_values.clone(), labels, divisor, normalization_scale, weight, False)
    fused = _run(gradient.clone(), tanh_values.clone(), labels, divisor, normalization_scale, weight, True)
    for got, want in zip(fused, baseline, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128, help="One official chunk (8 chunks for seq=1024).")
    parser.add_argument("--vocab", type=int, default=200058)
    parser.add_argument("--hidden", type=int, default=2304)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This screen requires CUDA; it is intentionally separate from CPU-only validation.")

    device = torch.device("cuda")
    torch.manual_seed(403)
    weight = torch.randn((args.vocab, args.hidden), device=device, dtype=torch.bfloat16) * 0.02
    labels = torch.randint(args.vocab, (args.rows,), device=device)
    labels[::17] = -100
    tanh = torch.rand((args.rows, args.vocab), device=device, dtype=torch.float32) * 2 - 1
    gradient = torch.randn_like(tanh) / args.vocab
    gradient[labels == -100] = float("nan")
    tanh[labels == -100] = float("nan")
    divisor = torch.tensor(3.5, device=device)
    normalization_scale = torch.tensor(1 / max(1, int((labels != -100).sum())), device=device)
    _assert_parity(gradient, tanh, labels, divisor, normalization_scale, weight)
    ignored_labels = torch.full_like(labels, -100)
    ignored_gradient = torch.full_like(gradient, float("nan"))
    ignored_tanh = torch.full_like(tanh, float("nan"))
    _assert_parity(
        ignored_gradient,
        ignored_tanh,
        ignored_labels,
        divisor,
        torch.tensor(0.25, device=device),
        weight,
    )
    zero_denominator = torch.tensor(0.0, device=device)
    zero_scale = torch.ones_like(zero_denominator) / zero_denominator
    _assert_parity(ignored_gradient, ignored_tanh, ignored_labels, divisor, zero_scale, weight)
    _assert_parity(
        ignored_gradient, ignored_tanh, ignored_labels, divisor, torch.tensor(float("nan"), device=device), weight
    )

    def measure(use_fused):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(2):
            _run(gradient.clone(), tanh.clone(), labels, divisor, normalization_scale, weight, use_fused)
        torch.cuda.synchronize()
        elapsed = 0.0
        for _ in range(args.iterations):
            work_gradient = gradient.clone()
            work_tanh = tanh.clone()
            torch.cuda.synchronize()
            start.record()
            _run(work_gradient, work_tanh, labels, divisor, normalization_scale, weight, use_fused)
            end.record()
            end.synchronize()
            elapsed += start.elapsed_time(end)
        return elapsed / args.iterations

    baseline_ms = measure(False)
    fused_ms = measure(True)
    print(
        f"rows={args.rows} vocab={args.vocab} hidden={args.hidden} "
        f"baseline_ms={baseline_ms:.3f} fused_ms={fused_ms:.3f} speedup={baseline_ms / fused_ms:.3f}x"
    )


if __name__ == "__main__":
    main()
