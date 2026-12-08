#!/usr/bin/env python3
"""Bounded SM120 grouped-GEMM screen for Triton software-pipeline depth.

The default arm calls the production `_run_grouped_mm` unchanged. Each candidate
calls the same production Triton JIT kernel with only `num_stages` overridden.
This is an external kernel preview, not an official Halo result.
"""

from __future__ import annotations

import json
import statistics
import sys
import time


EXPERTS = 128
TOP_K = 8
TOKENS = 2048  # seq 2k, batch 1 => 16,384 routed rows
ROUTING_SEED = 42
WEIGHT_SEED = 1042
BIAS_STD = 0.8
STAGES = (2, 3, 4, 5)
WARMUP = 4
ITERATIONS = 8
ROUNDS = 5


def _counts(torch) -> list[int]:
    gen = torch.Generator(device="cpu").manual_seed(ROUTING_SEED)
    bias = torch.randn(EXPERTS, generator=gen) * BIAS_STD
    scores = torch.randn(TOKENS, EXPERTS, generator=gen) + bias
    selected = scores.topk(TOP_K, dim=-1).indices.reshape(-1)
    return torch.bincount(selected, minlength=EXPERTS).tolist()


def _staged_call(module, torch, a, b, offs, stages: int):
    rows, k_size = a.shape
    experts, b_k, n_size = b.shape
    if k_size != b_k:
        raise ValueError(f"grouped_mm K mismatch: {k_size} != {b_k}")
    out = torch.empty((rows, n_size), device=a.device, dtype=a.dtype)
    if rows == 0 or n_size == 0:
        return out
    row_tiles = rows // module._BM + experts
    module._grouped_mm_kernel[(row_tiles * module.triton.cdiv(n_size, module._BN),)](
        a,
        b,
        offs,
        out,
        rows,
        k_size,
        n_size,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        NUM_EXPERTS=experts,
        BM=module._BM,
        BN=module._BN,
        BK=module._BK,
        num_warps=4,
        num_stages=stages,
    )
    return out


def _time_interleaved(torch, operations: dict[str, object]) -> dict:
    names = list(operations)
    for _ in range(WARMUP):
        for name in names:
            operations[name]()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for _ in range(ROUNDS):
        # Rotate the first arm per round to reduce order and thermal bias.
        shift = _ % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _iteration in range(ITERATIONS):
                operations[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / ITERATIONS)
    return {
        name: {"median_ms": statistics.median(values), "samples_ms": values}
        for name, values in samples.items()
    }


def _measure_case(module, torch, name: str, k_size: int, counts: list[int]) -> dict:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(WEIGHT_SEED + k_size)
    rows = TOKENS * TOP_K
    n_size = 2304
    offsets = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    a = torch.randn((rows, k_size), device=device, dtype=torch.bfloat16, generator=gen)
    b = torch.randn((EXPERTS, k_size, n_size), device=device, dtype=torch.bfloat16, generator=gen)
    b.requires_grad_(False)
    grad_out = torch.randn((rows, n_size), device=device, dtype=torch.bfloat16, generator=gen)

    operations = {
        "forward": (a, b),
        # Mirrors the production frozen-weight input-gradient stride view.
        "dx": (grad_out, b.transpose(-2, -1)),
    }
    measurements = {}
    for direction, (lhs, rhs) in operations.items():
        baseline = lambda lhs=lhs, rhs=rhs: module._run_grouped_mm(lhs, rhs, offsets)
        reference = baseline()
        arm_operations = {"default": baseline}
        variants_by_depth = {}
        for depth in STAGES:
            candidate = lambda lhs=lhs, rhs=rhs, depth=depth: _staged_call(
                module, torch, lhs, rhs, offsets, depth
            )
            key = f"stages_{depth}"
            try:
                actual = candidate()
            except Exception as error:  # noqa: BLE001 - keep other pipeline depths measurable.
                if type(error).__name__ != "OutOfResources":
                    raise
                variants_by_depth[depth] = {
                    "num_stages": depth,
                    "available": False,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                continue
            equal = bool(torch.equal(actual.view(torch.int16), reference.view(torch.int16)))
            delta = 0.0 if equal else float((actual.float() - reference.float()).abs().max().item())
            arm_operations[key] = candidate
            variants_by_depth[depth] = {
                "num_stages": depth,
                "available": True,
                "bitwise_equal": equal,
                "max_abs_diff": delta,
            }
            del actual
        arm_times = _time_interleaved(torch, arm_operations)
        baseline_time = arm_times["default"]
        variants = []
        for depth in STAGES:
            entry = variants_by_depth[depth]
            if not entry["available"]:
                variants.append(entry)
                continue
            candidate_time = arm_times[f"stages_{depth}"]
            variants.append({
                **entry,
                "timing": candidate_time,
                "speedup_vs_default": baseline_time["median_ms"] / candidate_time["median_ms"],
            })
        measurements[direction] = {"default": baseline_time, "variants": variants}
        del reference
    result = {
        "name": name,
        "assignments": rows,
        "experts": EXPERTS,
        "K": k_size,
        "N": n_size,
        "counts_summary": {
            "empty_experts": sum(x == 0 for x in counts),
            "min_nonzero": min((x for x in counts if x), default=0),
            "max": max(counts),
        },
        "directions": measurements,
    }
    del a, b, grad_out, offsets
    torch.cuda.empty_cache()
    return result


def main() -> int:
    try:
        import torch
        import halo.kernels.grouped_mm_sm120 as module

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("requires exactly one visible CUDA device")
        capability = torch.cuda.get_device_capability(0)
        gpu = torch.cuda.get_device_name(0)
        if capability != (12, 0) or "RTX PRO 6000" not in gpu:
            raise RuntimeError(f"requires RTX PRO 6000 SM120; found {gpu}, capability={capability}")
        counts = _counts(torch)
        started = time.monotonic()
        cases = [
            _measure_case(module, torch, "gate_up", 2304, counts),
            _measure_case(module, torch, "down", 1152, counts),
        ]
        report = {
            "schema": "halo-sm120-grouped-mm-pipeline-screen-v1",
            "classification": "external_kernel_preview_not_official",
            "gpu": gpu,
            "capability": list(capability),
            "production_tiles": {"BM": module._BM, "BN": module._BN, "BK": module._BK},
            "routing": {
                "tokens": TOKENS,
                "batch": 1,
                "top_k": TOP_K,
                "seed": ROUTING_SEED,
                "bias_std": BIAS_STD,
                "counts_by_expert": counts,
            },
            "num_stages": list(STAGES),
            "timing": {
                "method": "CUDA events; each arm warmed and timed independently in interleaved arm order",
                "warmup": WARMUP,
                "iterations_per_round": ITERATIONS,
                "rounds": ROUNDS,
            },
            "cases": cases,
            "wall_seconds": time.monotonic() - started,
        }
        print(json.dumps(report, separators=(",", ":")))
        return 0
    except Exception as error:  # The wrapper consumes stdout as JSON; keep failures on stderr.
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
