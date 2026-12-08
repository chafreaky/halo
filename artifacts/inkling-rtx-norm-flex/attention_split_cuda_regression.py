"""Real-CUDA regression for the Inkling FlexAttention batch-gradient split change.

Loads only the pinned d182 and 1496d9c0 attention modules, shares the stock
compiled FlexAttention and block-mask wrappers between them, and compares the
forward plus gradients for query, key, value, compact relative bias, and sinks.
This focused regression is not a Halo benchmark or training run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import sys
import traceback
from pathlib import Path

STOCK_COMMIT = "d18283633f241412d888c2d9a3c3858698be38bd"
CANDIDATE_COMMIT = "1496d9c0ab8ac988809e5803929b6604ab68d110"
ATTENTION_RELATIVE_PATH = Path("halo/models/attention/inkling2_relative_flex.py")
STOCK_SHA256 = "b982973ce3a0cb001cd79715208c783fff93ead10f407cd95f3d9db422dbb503"
CANDIDATE_SHA256 = "c3e58646b5baf69429a8bef0847696e0caaafae90dba5f6280802254281fedb8"
SEED = 426
LENGTH = 193
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
RELATIVE_EXTENT = 37
SLIDING_WINDOW = 64
TOLERANCE = {"fp32": {"atol": 2e-5, "rtol": 2e-4}, "bf16": {"atol": 0.025, "rtol": 0.025}}
GRAD_NAMES = ("query", "key", "value", "compact_bias", "sinks")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True, help="checkout/tree at the pinned d182 stock source")
    parser.add_argument("--candidate-root", type=Path, required=True, help="clean candidate tree at 1496d9c0")
    parser.add_argument("--logfile", type=Path, required=True, help="new file for detailed comparison and PASS marker")
    parser.add_argument("--dtype", choices=tuple(TOLERANCE), default="bf16")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def _configure_logging(logfile: Path) -> logging.Logger:
    if logfile.exists():
        raise FileExistsError(f"refusing to overwrite attention split log: {logfile}")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("attention_split_cuda_regression")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(logfile, mode="x"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import attention implementation from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _check_source(root: Path, *, expected_sha256: str, label: str) -> tuple[Path, str]:
    source = root / ATTENTION_RELATIVE_PATH
    if not source.is_file():
        raise FileNotFoundError(f"{label} attention source is missing: {source}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{label} source mismatch: expected SHA256 {expected_sha256}, got {digest}")
    return source, digest


def _packed_positions(torch, batch: int, device) -> tuple[object, object]:
    positions = torch.zeros((batch, LENGTH), dtype=torch.int32, device=device)
    valid = torch.ones((batch, LENGTH), dtype=torch.int32, device=device)
    pad = (0, 7, 3)[:batch]
    patterns = ((72, 56, 65), (70, 60, 56), (80, 57, 53))
    for row in range(batch):
        cursor = pad[row]
        if cursor:
            valid[row, :cursor] = 0
        for segment_length in patterns[row]:
            positions[row, cursor : cursor + segment_length] = torch.arange(
                segment_length, dtype=torch.int32, device=device
            )
            cursor += segment_length
        if cursor != LENGTH:
            raise AssertionError(f"packed row {row} length is {cursor}, expected {LENGTH}")
    return positions, valid


def _base_inputs(torch, *, batch: int, dtype, device, seed: int) -> dict[str, object]:
    generator = torch.Generator(device=device).manual_seed(seed + batch)
    raw_bias = torch.randn(
        (batch, LENGTH, HEADS, RELATIVE_EXTENT), device=device, dtype=dtype, generator=generator
    )
    base = {
        "query": torch.randn((batch, HEADS, LENGTH, HEAD_DIM), device=device, dtype=dtype, generator=generator),
        "key": torch.randn((batch, KV_HEADS, LENGTH, HEAD_DIM), device=device, dtype=dtype, generator=generator),
        "value": torch.randn((batch, KV_HEADS, LENGTH, HEAD_DIM), device=device, dtype=dtype, generator=generator),
        # This transpose matches Inkling's compact [B,Q,H,relative_extent] projection output.
        "raw_bias": raw_bias,
        "sinks": torch.randn((batch, HEADS, LENGTH, 1), device=device, dtype=dtype, generator=generator),
        "grad_output": torch.randn((batch, LENGTH, HEADS, HEAD_DIM), device=device, dtype=dtype, generator=generator),
    }
    return base


def _run_case(torch, function, base: dict[str, object], positions, attention_mask):
    query = base["query"].detach().clone().requires_grad_(True)
    key = base["key"].detach().clone().requires_grad_(True)
    value = base["value"].detach().clone().requires_grad_(True)
    raw_bias = base["raw_bias"].detach().clone().requires_grad_(True)
    compact_bias = raw_bias.transpose(1, 2)
    sinks = base["sinks"].detach().clone().requires_grad_(True)
    output, aux = function(
        torch.nn.Identity(),
        query,
        key,
        value,
        attention_mask,
        HEAD_DIM**-0.5,
        sliding_window=SLIDING_WINDOW,
        position_bias=compact_bias,
        sinks=sinks,
        position_ids=positions,
    )
    if aux is not None:
        raise AssertionError(f"expected the registered Inkling wrapper's (output, None), got aux={aux!r}")
    grads = torch.autograd.grad(
        output,
        (query, key, value, raw_bias, sinks),
        grad_outputs=base["grad_output"],
    )
    torch.cuda.synchronize()
    return output.detach(), {name: grad.detach() for name, grad in zip(GRAD_NAMES, grads, strict=True)}, {
        "query_stride": list(query.stride()),
        "key_stride": list(key.stride()),
        "value_stride": list(value.stride()),
        "compact_bias_stride": list(compact_bias.stride()),
        "compact_bias_contiguous": compact_bias.is_contiguous(),
        "sinks_stride": list(sinks.stride()),
        "output_shape": list(output.shape),
    }


def _difference(torch, actual, expected, *, atol: float, rtol: float) -> dict:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "passed": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype),
        }
    a, e = actual.float(), expected.float()
    delta = (a - e).abs()
    allowance = atol + rtol * e.abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(e).all())
    failed = int((delta > allowance).sum().item()) if finite else delta.numel()
    return {
        "passed": finite and failed == 0,
        "finite": finite,
        "failed_elements": failed,
        "elements": delta.numel(),
        "max_abs": float(delta.max().item()) if delta.numel() else 0.0,
        "rms_abs": float(torch.mean(delta.square()).sqrt().item()) if delta.numel() else 0.0,
        "max_scaled_error": float((delta / allowance.clamp_min(torch.finfo(torch.float32).tiny)).max().item())
        if delta.numel()
        else 0.0,
    }


def run_regression(args: argparse.Namespace, logger: logging.Logger) -> dict:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible CUDA device, got count={torch.cuda.device_count()}")
    device = torch.device("cuda", 0)
    gpu_name = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    if capability != (12, 0) or "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"requires RTX PRO 6000 SM120; found {gpu_name}, capability={capability}")
    stock_path, stock_hash = _check_source(args.stock_root, expected_sha256=STOCK_SHA256, label="stock")
    candidate_path, candidate_hash = _check_source(
        args.candidate_root, expected_sha256=CANDIDATE_SHA256, label="candidate"
    )
    stock = _load_module("_inkling_relative_flex_d182", stock_path)
    candidate = _load_module("_inkling_relative_flex_1496d9c0", candidate_path)

    # Both implementations intentionally execute the exact same compiled Flex and mask wrappers and helper code.
    # The only tested delta is the source commit's per-input row slicing vs split(1, dim=0).
    candidate._compiled_flex = stock._compiled_flex
    candidate._compiled_block_mask = stock._compiled_block_mask
    candidate._row_block_masks = stock._row_block_masks
    candidate._relative_score_mod = stock._relative_score_mod
    if candidate._compiled_flex is not stock._compiled_flex:
        raise AssertionError("stock/candidate Flex wrapper was not shared")

    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    tolerance = TOLERANCE[args.dtype]
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    logger.info("stock_commit=%s stock_sha256=%s", STOCK_COMMIT, stock_hash)
    logger.info("candidate_commit=%s candidate_sha256=%s", CANDIDATE_COMMIT, candidate_hash)
    logger.info("gpu=%s capability=%s dtype=%s seed=%s", gpu_name, capability, args.dtype, args.seed)
    logger.info(
        "Shared exact wrappers: flex=%s block_mask=%s; q_heads=%s kv_heads=%s head_dim=%s len=%s extent=%s window=%s",
        candidate._compiled_flex is stock._compiled_flex,
        candidate._compiled_block_mask is stock._compiled_block_mask,
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        LENGTH,
        RELATIVE_EXTENT,
        SLIDING_WINDOW,
    )

    cases = []
    all_passed = True
    for batch in (1, 3):
        positions, attention_mask = _packed_positions(torch, batch, device)
        base = _base_inputs(torch, batch=batch, dtype=dtype, device=device, seed=args.seed)
        # First stock invocation initializes the only compiled FlexAttention and block-mask wrappers; candidate
        # then reuses those exact wrapper objects. Keep this as the small test's one natural warm compilation.
        expected, expected_grads, layout = _run_case(
            torch, stock.inkling2_relative_flex_attention, base, positions, attention_mask
        )
        actual, actual_grads, candidate_layout = _run_case(
            torch, candidate.inkling2_relative_flex_attention, base, positions, attention_mask
        )
        if layout != candidate_layout:
            raise AssertionError(f"stock/candidate operand layout mismatch: {layout} != {candidate_layout}")
        output_error = _difference(torch, actual, expected, **tolerance)
        gradient_errors = {
            name: _difference(torch, actual_grads[name], expected_grads[name], **tolerance) for name in GRAD_NAMES
        }
        passed = output_error["passed"] and all(error["passed"] for error in gradient_errors.values())
        all_passed &= passed
        case = {
            "batch": batch,
            "length": LENGTH,
            "packed_position_segments": [list(row) for row in ((72, 56, 65), (70, 60, 56), (80, 57, 53))[:batch]],
            "padding_tokens": [0, 7, 3][:batch],
            "layout": layout,
            "output": output_error,
            "gradients": gradient_errors,
            "passed": passed,
        }
        logger.info(
            "batch=%s output_max_abs=%.3e output_pass=%s compact_bias_stride=%s contiguous=%s",
            batch,
            output_error.get("max_abs", math.inf),
            output_error["passed"],
            layout["compact_bias_stride"],
            layout["compact_bias_contiguous"],
        )
        for name, error in gradient_errors.items():
            logger.info(
                "batch=%s grad_%s max_abs=%.3e rms_abs=%.3e max_scaled=%.3e pass=%s",
                batch,
                name,
                error.get("max_abs", math.inf),
                error.get("rms_abs", math.inf),
                error.get("max_scaled_error", math.inf),
                error["passed"],
            )
        cases.append(case)

    report = {
        "schema": "inkling-relative-flex-batch-split-cuda-v1",
        "classification": "focused_real_cuda_regression_not_official_benchmark",
        "passed": all_passed,
        "stock_commit": STOCK_COMMIT,
        "stock_sha256": stock_hash,
        "candidate_commit": CANDIDATE_COMMIT,
        "candidate_sha256": candidate_hash,
        "gpu": gpu_name,
        "capability": list(capability),
        "dtype": args.dtype,
        "seed": args.seed,
        "tolerance": tolerance,
        "cases": cases,
        "backend": "same stock torch.compile(flex_attention, dynamic=True) and create_block_mask wrappers shared between modules",
    }
    marker = "__INKLING_FLEX_BATCH_SPLIT_PASS__" if all_passed else "__INKLING_FLEX_BATCH_SPLIT_FAIL__"
    logger.info("%s %s", marker, json.dumps(report, sort_keys=True))
    if not all_passed:
        raise AssertionError("stock/candidate output or one of the five input gradients exceeded tolerance")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = _configure_logging(args.logfile)
    try:
        run_regression(args, logger)
        return 0
    except Exception as error:  # noqa: BLE001 - include a full trace and an unambiguous failure marker in the log.
        logger.error("__INKLING_FLEX_BATCH_SPLIT_FAIL__ %s: %s", type(error).__name__, error)
        logger.error("%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
