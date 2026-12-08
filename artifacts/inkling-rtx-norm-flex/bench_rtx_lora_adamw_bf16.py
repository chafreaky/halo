#!/usr/bin/env python3
"""Compare the official Inkling-2-Mini LoRA AdamWBF16 path on RTX SM120 with a forced multi-tensor Triton launch.

This is an external microbenchmark: it imports the candidate checkout but does not modify it. The official 1024x1
row has 240 BF16 adapter tensors (7,716,864 elements) and AdamWBF16 reports one tensor per fused launch on RTX.
The alternate arm changes only the optimizer's internal launch cap to 256. Both arms use the same parameters,
gradients, hyperparameters, optimizer step counts and deterministic stochastic-rounding seeds.

Run inside the checkout's CUDA environment, for example:
  python /path/to/bench_rtx_lora_adamw_bf16.py --halo-root /path/to/halo-rtx-pro-6000 --steps 100 --repeats 5

The script refuses non-SM120 devices. It reports dispatch+device wall time and CUDA-event stream time separately.
The launch-counter pass is outside both timed regions; do not use profiler timings as the primary result because
instrumentation overhead is significant for the 240-launch arm.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

LAYERS = 24
RANK = 16
HIDDEN = 2304
TRAINABLE_NUMEL = 7_716_864
OFFICIAL_REFERENCE = "rtx-stock-d1828363-01/official/1024x1/base-1"
PROJECTIONS = (
    ("q_proj", HIDDEN, 3072),
    ("k_proj", HIDDEN, 1024),
    ("v_proj", HIDDEN, 1024),
    ("o_proj", 3072, HIDDEN),
    ("relative_position_bias", HIDDEN, 384),
)


def named_shapes() -> list[tuple[str, tuple[int, int]]]:
    shapes = []
    for layer in range(LAYERS):
        for target, in_features, out_features in PROJECTIONS:
            prefix = f"base_model.model.model.language_model.layers.{layer}.self_attn.{target}.linear"
            shapes.extend(
                (
                    (f"{prefix}.lora_A.default.weight", (RANK, in_features)),
                    (f"{prefix}.lora_B.default.weight", (out_features, RANK)),
                )
            )
    assert len(shapes) == 240
    assert sum(rows * cols for _, (rows, cols) in shapes) == TRAINABLE_NUMEL
    return shapes


def make_optimizer(AdamWBF16, *, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    named = []
    for name, shape in named_shapes():
        data = torch.randn(
            shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        param = torch.nn.Parameter(data)
        param.grad = torch.randn(
            shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        named.append((name, param))
    optimizer = AdamWBF16(
        named, lr=1.0e-4, betas=(0.9, 0.999), eps=1.0e-8, weight_decay=0.0
    )
    return optimizer


def with_launch_cap(optimizer_module, cap: int):
    """Temporarily force the production scheduler's per-launch tensor cap, returning a restoration closure."""
    original = optimizer_module._tensors_per_launch
    optimizer_module._tensors_per_launch = lambda _device: cap

    def restore():
        optimizer_module._tensors_per_launch = original

    return restore


def count_launches(optimizer_module, optimizer, cap: int) -> int:
    restore_cap = with_launch_cap(optimizer_module, cap)
    original_launch = optimizer_module._launch_fused
    count = 0

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return original_launch(*args, **kwargs)

    optimizer_module._launch_fused = counted
    try:
        optimizer.step()
        torch.cuda.synchronize()
    finally:
        optimizer_module._launch_fused = original_launch
        restore_cap()
    return count


def assert_bitwise_match(
    AdamWBF16, optimizer_module, repeats: int
) -> dict[str, int | bool]:
    reference = make_optimizer(AdamWBF16, seed=314159)
    grouped = make_optimizer(AdamWBF16, seed=314159)
    reference_params = reference.param_groups[0]["params"]
    grouped_params = grouped.param_groups[0]["params"]
    assert len(reference_params) == len(grouped_params) == 240
    for left, right in zip(reference_params, grouped_params, strict=True):
        assert torch.equal(left, right)
        assert torch.equal(left.grad, right.grad)

    # The reference uses the official SM120 cap. The grouped arm is the same fused Triton implementation with its
    # launch cap increased; names and per-step Philox seeds still identify each tensor and do not depend on packing.
    restore_cap = with_launch_cap(optimizer_module, 1)
    try:
        for _ in range(repeats):
            reference.step()
            with with_cap_context(optimizer_module, 256):
                grouped.step()
            for lp, rp in zip(reference_params, grouped_params, strict=True):
                if not torch.equal(lp, rp):
                    raise AssertionError(
                        "weight parity failed; stochastic rounding or grouped block indexing changed"
                    )
                ls, rs = reference.state[lp], grouped.state[rp]
                for key in ("exp_avg", "exp_avg_sq"):
                    if not torch.equal(ls[key], rs[key]):
                        raise AssertionError(
                            f"{key} parity failed after step {ls['step']}"
                        )
                assert ls["step"] == rs["step"]
    finally:
        restore_cap()

    del reference, grouped, reference_params, grouped_params
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return {"bitwise_weights_and_moments": True, "steps_checked": repeats}


class with_cap_context:
    def __init__(self, optimizer_module, cap: int):
        self.optimizer_module = optimizer_module
        self.cap = cap

    def __enter__(self):
        self.original = self.optimizer_module._tensors_per_launch
        self.optimizer_module._tensors_per_launch = lambda _device: self.cap

    def __exit__(self, *_exc):
        self.optimizer_module._tensors_per_launch = self.original


def time_arm(
    AdamWBF16, optimizer_module, cap: int, warmup: int, steps: int, repeats: int
) -> dict:
    wall_ms, stream_ms, host_enqueue_ms = [], [], []
    for repeat in range(repeats):
        optimizer = make_optimizer(AdamWBF16, seed=271828 + repeat)
        restore_cap = with_launch_cap(optimizer_module, cap)
        try:
            for _ in range(warmup):
                optimizer.step()
            torch.cuda.synchronize()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            wall_start = time.perf_counter()
            for _ in range(steps):
                optimizer.step()
            host_done = time.perf_counter()
            end.record()
            end.synchronize()
            wall_done = time.perf_counter()
            host_enqueue_ms.append((host_done - wall_start) * 1000 / steps)
            wall_ms.append((wall_done - wall_start) * 1000 / steps)
            stream_ms.append(start.elapsed_time(end) / steps)
        finally:
            restore_cap()
        del optimizer
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return {
        "wall_ms_per_step_median": statistics.median(wall_ms),
        "stream_ms_per_step_median": statistics.median(stream_ms),
        "host_enqueue_ms_per_step_median": statistics.median(host_enqueue_ms),
        "wall_ms_per_step_repeats": wall_ms,
        "stream_ms_per_step_repeats": stream_ms,
        "host_enqueue_ms_per_step_repeats": host_enqueue_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--halo-root",
        type=Path,
        required=True,
        help="active Halo checkout to benchmark",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--parity-steps", type=int, default=2)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or args.warmup < 1 or args.parity_steps < 1:
        parser.error("warmup, steps, repeats and parity-steps must all be positive")
    root = args.halo_root.expanduser().resolve()
    if not (root / "halo/optimizers/adamw_bf16.py").is_file():
        parser.error(
            f"{root} is not a Halo checkout with halo/optimizers/adamw_bf16.py"
        )
    sys.path.insert(0, str(root))

    from halo.optimizers import adamw_bf16 as optimizer_module
    from halo.optimizers.adamw_bf16 import AdamWBF16

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability != (12, 0):
        raise SystemExit(
            f"expected RTX PRO 6000 SM120 (12.0), got {torch.cuda.get_device_name(device)} {capability}"
        )
    actual_cap = optimizer_module._tensors_per_launch(device)
    if actual_cap != 1:
        raise SystemExit(
            f"checkout's reported SM120 launch cap is {actual_cap}, expected the official one-tensor path"
        )

    parity = assert_bitwise_match(AdamWBF16, optimizer_module, args.parity_steps)
    counter_base = make_optimizer(AdamWBF16, seed=7)
    counter_grouped = make_optimizer(AdamWBF16, seed=7)
    single_launch_count = count_launches(optimizer_module, counter_base, 1)
    grouped_launch_count = count_launches(optimizer_module, counter_grouped, 256)
    if single_launch_count != 240 or grouped_launch_count != 1:
        raise AssertionError(
            f"unexpected launch counts: official cap=1 -> {single_launch_count}, forced cap=256 -> {grouped_launch_count}; "
            "the measured grouped launch may have split on an unexpected dtype/alignment/hparam key"
        )
    del counter_base, counter_grouped
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    result = {
        "reference": OFFICIAL_REFERENCE,
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": capability,
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "official_sm120_tensor_cap": actual_cap,
        "forced_multi_tensor_cap": 256,
        "trainable_parameter_tensors": 240,
        "trainable_parameter_numel": TRAINABLE_NUMEL,
        "shapes": [{"name": n, "shape": s} for n, s in named_shapes()],
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING", "unset"),
        "parity": parity,
        "kernel_launches_per_step": {
            "official_one_tensor": single_launch_count,
            "forced_multi_tensor": grouped_launch_count,
        },
        "warmup_steps": args.warmup,
        "steps_per_repeat": args.steps,
        "repeats": args.repeats,
        "timing": {
            "official_one_tensor": time_arm(
                AdamWBF16, optimizer_module, 1, args.warmup, args.steps, args.repeats
            ),
            "forced_multi_tensor": time_arm(
                AdamWBF16, optimizer_module, 256, args.warmup, args.steps, args.repeats
            ),
        },
        "notes": [
            "Kernel-launch counts are gathered in a separate instrumented step, never in the timed loops.",
            "CUDA-event time includes queued copies and stream gaps; synchronized wall time includes host table construction, pinning, dispatch, and device completion.",
            "Profiler traces are intentionally excluded from the primary timings due to launch instrumentation overhead.",
            "All trainable shapes match the official model view; each LoRA tensor is contiguous BF16 with a populated BF16 gradient.",
        ],
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.json_out:
        args.json_out.expanduser().write_text(rendered + "\n")


if __name__ == "__main__":
    main()
