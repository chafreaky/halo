#!/usr/bin/env python3
"""Launch pinned Halo SFT with an opt-in, fail-closed paired-word packed expert diagnostic.

The probe keeps Halo's BF16 expert parameters resident as the reference/fallback. It injects only after the official
policy loader returns, validates small forward/dX cases against those BF16 weights, and then routes eligible grouped
base projections on selected layers through the paired-word kernels. Base weights must be frozen; LoRA gradients stay
on the normal path. This is a training-throughput/activation-gradient diagnostic, not a residency measurement.

Example:
  python work/rtx_packed_training_probe.py -- --config /path/to/sft.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time
import types

PINNED_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEFAULT_SNAPSHOT = Path(
    "/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/"
    + PINNED_REVISION
)
DEFAULT_REPO = Path(__file__).resolve().parent / "halo-rtx-packed-training"


def _load_words(repo_root: Path):
    path = Path(__file__).resolve().parent / "rtx_packed_gemm_words.py"
    spec = importlib.util.spec_from_file_location("rtx_packed_gemm_words", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import paired-word kernel screen: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    sys.path.insert(0, str(repo_root))
    return module


def _digest(tensor) -> str:
    import torch

    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _exact(actual, expected) -> tuple[bool, int]:
    import torch

    left, right = (
        actual.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
    )
    different = left != right
    return not bool(different.any().item()), int(different.sum().item())


def _times(fn, torch, warmups=2, repeats=3):
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return {
        "round_ms": [round(v, 4) for v in values],
        "median_ms": round(sorted(values)[len(values) // 2], 4),
    }


def _checkpoint_keys(snapshot: Path, layer: int, projection: str, fmt: str):
    import torch

    prefix = f"model.llm.layers.{layer}.mlp.experts.{projection}"
    suffixes = (
        ("", "_scale", "_amax", "_outer_scale_denominator")
        if fmt == "nvfp4"
        else ("", "_scale")
    )
    keys = [projection + suffix for suffix in suffixes]
    from safetensors import safe_open

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(
        str(snapshot / index[prefix]), framework="pt", device="cpu"
    ) as handle:
        values = {
            key: handle.get_tensor(prefix + suffix)
            for key, suffix in zip(keys, suffixes, strict=True)
        }
    if fmt == "nvfp4":
        values[projection + "_amax"] = values[projection + "_amax"].to(
            dtype=torch.bfloat16
        )
        values[projection + "_outer_scale_denominator"] = values[
            projection + "_outer_scale_denominator"
        ].to(dtype=torch.bfloat16)
    return values


def _load_projection(words, snapshot, layer, attr, fmt, interleave, device):
    import torch

    started = time.perf_counter()
    projection = "w13_weight" if attr == "gate_up_proj" else "w2_weight"
    raw = _checkpoint_keys(snapshot, layer, projection, fmt)
    data = raw[projection].to(device=device)
    scales = raw[projection + "_scale"].to(device=device)
    global_scale = None
    if fmt == "nvfp4":
        global_scale = (
            (
                raw[projection + "_amax"].float()
                / raw[projection + "_outer_scale_denominator"].float()
            )
            .contiguous()
            .to(device)
        )
    # prepack_forward iterates experts and bounded K chunks; original packed arrays remain the dX source.
    forward_data, forward_scales = words.prepack_forward(
        data, scales, fmt, interleave, chunk_k=256
    )
    torch.cuda.synchronize(device)
    return {
        "load_h2d_and_prepack_wall_ms": round(
            (time.perf_counter() - started) * 1000, 3
        ),
        "format": fmt,
        "interleave": interleave,
        "logical_n": int(data.shape[1]),
        "logical_k": int(data.shape[2]) * (2 if fmt == "nvfp4" else 1),
        "forward_data": forward_data,
        "forward_scales": forward_scales,
        "backward_data": data,
        "backward_scales": scales,
        "global_scale": global_scale,
        "resident_bytes": sum(
            t.numel() * t.element_size()
            for t in (forward_data, forward_scales, data, scales)
        )
        + (
            0
            if global_scale is None
            else global_scale.numel() * global_scale.element_size()
        ),
    }


def _install_after_model_load(model, model_config, options, usage):
    import torch
    from safetensors import safe_open  # noqa: F401 - confirms the required loader dependency before mutation
    from halo.distributed.expert_parallel.moe_layer.layer import (
        named_ep_layers,
        EPMoELayerBase,
    )
    from halo.kernels.grouped_mm_sm120 import _run_grouped_mm

    snapshot: Path = options.snapshot
    if not snapshot.is_dir():
        raise FileNotFoundError(
            f"Pinned checkpoint snapshot is unavailable: {snapshot}"
        )
    configured_path = str(model_config.model_name_or_path)
    configured_revision = getattr(model_config, "model_revision", None)
    if configured_revision not in (None, PINNED_REVISION):
        raise RuntimeError(
            f"Refusing non-pinned model revision {configured_revision!r}"
        )
    if configured_path == "thinkingmachines/Inkling-2-Mini":
        if configured_revision != PINNED_REVISION:
            raise RuntimeError(
                "Hub model source must set the pinned revision explicitly"
            )
    elif PINNED_REVISION not in configured_path:
        raise RuntimeError(f"Refusing unexpected model source {configured_path!r}")
    if snapshot.name != PINNED_REVISION:
        raise RuntimeError(
            f"Snapshot directory must end in the pinned revision {PINNED_REVISION}"
        )
    checkpoint_config = json.loads((snapshot / "config.json").read_text())
    if checkpoint_config.get("model_type") != "inkling2_loop":
        raise RuntimeError(
            "Pinned snapshot is not the expected Inkling-2-Mini checkpoint"
        )
    if checkpoint_config.get("quantization_config", {}).get("quant_algo") != "NVFP4":
        raise RuntimeError(
            "Pinned snapshot does not declare the expected packed NVFP4 release"
        )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("Packed training probe requires one SM120 CUDA device")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This first training probe supports one process only")

    layers = named_ep_layers(model)
    layer_re = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)(?:\.|$)")
    requested = set(options.layers)
    selected = {}
    for name, module in layers:
        match = layer_re.search(name)
        if match and int(match.group(1)) in requested:
            selected.setdefault(int(match.group(1)), []).append((name, module))
    absent = requested - selected.keys()
    if absent:
        raise RuntimeError(
            f"Requested Inkling EP layers are absent after load: {sorted(absent)}"
        )
    if any(len(entries) != 1 for entries in selected.values()):
        raise RuntimeError(
            f"Expected one EP wrapper per requested layer, got { {k: len(v) for k, v in selected.items()} }"
        )

    generator = torch.Generator(device="cuda").manual_seed(options.seed)
    installed = []
    for layer_idx in sorted(requested):
        name, module = selected[layer_idx][0]
        if not isinstance(module, EPMoELayerBase) or not module._use_grouped_mm:
            raise RuntimeError(
                f"{name}: expected grouped EPMoELayerBase for packed diagnostic"
            )
        if getattr(module, "has_frozen_banks", False) or module._lowp is not None:
            raise RuntimeError(
                f"{name}: expected resident BF16 base weights as the diagnostic reference"
            )
        if module.experts_per_rank != 128 or module.ep_size != 1:
            raise RuntimeError(f"{name}: expected all 128 experts resident on one rank")
        fmt = "nvfp4" if layer_idx < 20 else "mxfp8"
        original_base_proj = module._expert_base_proj
        projection_configs = {}
        for attr, interleave in (("gate_up_proj", True), ("down_proj", False)):
            weight = getattr(module, attr, None)
            if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 3:
                raise RuntimeError(
                    f"{name}.{attr}: resident BF16 [E,K,N] parameter is absent"
                )
            if weight.dtype != torch.bfloat16 or weight.requires_grad:
                raise RuntimeError(
                    f"{name}.{attr}: expected frozen BF16 base weights (LoRA may train separately)"
                )
            cfg = _load_projection(
                options.words, snapshot, layer_idx, attr, fmt, interleave, weight.device
            )
            if tuple(weight.shape) != (
                cfg["backward_data"].shape[0],
                cfg["logical_k"],
                cfg["logical_n"],
            ):
                raise RuntimeError(
                    f"{name}.{attr}: checkpoint layout {cfg['logical_k'], cfg['logical_n']} differs from live BF16 {tuple(weight.shape)}"
                )
            # Validate actual loader result before any call can select the candidate.
            usage[(name, attr)] = {
                "packed_fwd_calls": 0,
                "packed_fwd_rows": 0,
                "packed_dx_calls": 0,
                "forward_by_rows": {},
                "dx_by_rows": {},
                "bf16_fallback_calls": 0,
                "routed_rows": 0,
                "max_routed_rows": 0,
            }
            experts, k, n = weight.shape
            hist = (
                torch.arange(1, experts + 1, device=weight.device, dtype=torch.int64)
                % 5
                + 1
            )
            hist[1] = 0
            rows = options.validation_rows
            hist = (hist * rows // hist.sum()).to(torch.int32)
            hist[0] += rows - int(hist.sum().item())
            offs = hist.cumsum(0).to(torch.int32)
            x = torch.randn(
                (rows, k), device=weight.device, dtype=weight.dtype, generator=generator
            )
            dy = torch.randn(
                (rows, n), device=weight.device, dtype=weight.dtype, generator=generator
            )
            baseline_y = _run_grouped_mm(x, weight.detach(), offs)
            packed_y = options.words.packed_mm(
                x,
                cfg["forward_data"],
                cfg["forward_scales"],
                cfg["global_scale"],
                offs,
                fmt,
                interleave,
                prepacked=True,
                logical_n=n,
                logical_k=k,
            )
            baseline_dx = _run_grouped_mm(dy, weight.detach().transpose(1, 2), offs)
            packed_dx = options.words.packed_mm(
                dy,
                cfg["backward_data"],
                cfg["backward_scales"],
                cfg["global_scale"],
                offs,
                fmt,
                interleave,
                True,
            )
            exact_y, diff_y = _exact(packed_y, baseline_y)
            exact_dx, diff_dx = _exact(packed_dx, baseline_dx)
            if not (exact_y and exact_dx):
                raise RuntimeError(
                    f"{name}.{attr}: packed weights failed BF16 independence gate: fwd mismatches={diff_y}, dX mismatches={diff_dx}"
                )
            record = {
                "phase": "pretrain_validation",
                "layer": name,
                "projection": attr,
                "format": fmt,
                "rows": rows,
                "empty_expert": True,
                "bf16_weight_first_column_sha256": _digest(weight[:, :, 0]),
                "fwd_bitwise_equal": exact_y,
                "dx_bitwise_equal": exact_dx,
                "packed_forward_ms": _times(
                    lambda: options.words.packed_mm(
                        x,
                        cfg["forward_data"],
                        cfg["forward_scales"],
                        cfg["global_scale"],
                        offs,
                        fmt,
                        interleave,
                        prepacked=True,
                        logical_n=n,
                        logical_k=k,
                    ),
                    torch,
                ),
                "bf16_forward_ms": _times(
                    lambda: _run_grouped_mm(x, weight.detach(), offs), torch
                ),
                "packed_dx_ms": _times(
                    lambda: options.words.packed_mm(
                        dy,
                        cfg["backward_data"],
                        cfg["backward_scales"],
                        cfg["global_scale"],
                        offs,
                        fmt,
                        interleave,
                        True,
                    ),
                    torch,
                ),
                "bf16_dx_ms": _times(
                    lambda: _run_grouped_mm(dy, weight.detach().transpose(1, 2), offs),
                    torch,
                ),
                "extra_packed_bytes": cfg["resident_bytes"],
                "packed_load_h2d_and_prepack_wall_ms": cfg[
                    "load_h2d_and_prepack_wall_ms"
                ],
                "timing_scope": "pretrain kernel probe only; excludes packed load and prepack from GEMM events",
            }
            print(json.dumps(record, sort_keys=True), flush=True)
            del x, dy, baseline_y, packed_y, baseline_dx, packed_dx
            projection_configs[attr] = cfg

        def instrumented(
            this,
            x,
            weight_attr,
            offs,
            out_dtype,
            *,
            projection_configs=projection_configs,
            original_base_proj=original_base_proj,
            name=name,
        ):
            cfg = projection_configs.get(weight_attr)
            if cfg is None:
                return original_base_proj(x, weight_attr, offs, out_dtype)
            counter = usage[(name, weight_attr)]
            if x.shape[0] > options.max_routed_assignments:
                if getattr(options, "release_bf16", False):
                    raise RuntimeError(
                        "Packed-only residency screen exceeded validated assignment range"
                    )
                counter["bf16_fallback_calls"] += 1
                return original_base_proj(x, weight_attr, offs, out_dtype)
            rows = int(x.shape[0])
            counter["forward_by_rows"][rows] = (
                counter["forward_by_rows"].get(rows, 0) + 1
            )
            counter["packed_fwd_calls"] += 1
            counter["routed_rows"] += int(x.shape[0])
            counter["max_routed_rows"] = max(
                counter["max_routed_rows"], int(x.shape[0])
            )
            return _PackedBaseProjection.apply(
                x,
                cfg["forward_data"],
                cfg["forward_scales"],
                cfg["backward_data"],
                cfg["backward_scales"],
                cfg["global_scale"],
                offs,
                options.words,
                cfg["format"],
                cfg["interleave"],
                cfg["logical_n"],
                cfg["logical_k"],
                options.max_routed_assignments,
                counter,
            )

        if getattr(options, "release_bf16", False):
            import weakref

            for attr, cfg in projection_configs.items():
                param = getattr(module, attr)
                assert not param.requires_grad
                usage["released_refs"].append(weakref.ref(param))
                usage["released_bytes"] += param.numel() * param.element_size()
                usage["packed_bytes"] += cfg["resident_bytes"]
                delattr(module, attr)
                del param
                for field, suffix in (
                    ("backward_data", "_frozen_data"),
                    ("backward_scales", "_frozen_scales"),
                    ("global_scale", "_frozen_global"),
                    ("forward_data", "_prepacked_data"),
                    ("forward_scales", "_prepacked_scales"),
                ):
                    tensor = cfg[field]
                    if tensor is not None:
                        module.register_buffer(
                            attr + suffix,
                            tensor.reshape(tensor.shape[0], -1)
                            if field == "global_scale"
                            else tensor,
                            persistent=False,
                        )
            module._frozen_formats = {
                attr: cfg["format"] for attr, cfg in projection_configs.items()
            }
            assert (
                module.has_frozen_banks
                and module._expert_intermediate_width()
                == projection_configs["down_proj"]["logical_k"]
            )

            def reject_single(*args, **kwargs):
                raise RuntimeError(
                    "Packed-only training screen requires grouped expert execution"
                )

            module._expert_base_proj_single = reject_single
        module._expert_base_proj = types.MethodType(instrumented, module)
        installed.append(
            {"layer": name, "format": fmt, "projections": sorted(projection_configs)}
        )
    usage["installed"] = installed
    print(
        json.dumps(
            {
                "phase": "packed_kernel_installed",
                "layers": installed,
                "max_routed_assignments": options.max_routed_assignments,
                "bf16_parameters_retained": not getattr(options, "release_bf16", False),
                "residency_scope": "packed-only selected layers"
                if getattr(options, "release_bf16", False)
                else "BF16 baseline plus original and forward-prepacked packed buffers for selected layers; not a residency estimate",
            },
            sort_keys=True,
        ),
        flush=True,
    )


class _PackedBaseProjection:
    """Late-bound torch.autograd.Function wrapper to avoid a module-level torch dependency in this launcher."""

    _function = None

    @classmethod
    def apply(cls, *args):
        if cls._function is None:
            import torch

            class PackedFunction(torch.autograd.Function):
                @staticmethod
                def forward(
                    ctx,
                    x,
                    fdata,
                    fscales,
                    bdata,
                    bscales,
                    global_scale,
                    offs,
                    words,
                    fmt,
                    interleave,
                    logical_n,
                    logical_k,
                    max_rows,
                    counter,
                ):
                    ctx.save_for_backward(bdata, bscales, offs)
                    ctx.words, ctx.global_scale = words, global_scale
                    ctx.fmt, ctx.interleave = fmt, interleave
                    ctx.logical_n, ctx.logical_k = logical_n, logical_k
                    ctx.counter = counter
                    ctx.counter["packed_fwd_rows"] += int(x.shape[0])
                    return words.packed_mm(
                        x,
                        fdata,
                        fscales,
                        global_scale,
                        offs,
                        fmt,
                        interleave,
                        prepacked=True,
                        logical_n=logical_n,
                        logical_k=logical_k,
                    )

                @staticmethod
                def backward(ctx, grad_output):
                    bdata, bscales, offs = ctx.saved_tensors
                    rows = int(grad_output.shape[0])
                    ctx.counter["dx_by_rows"][rows] = (
                        ctx.counter["dx_by_rows"].get(rows, 0) + 1
                    )
                    ctx.counter["packed_dx_calls"] += 1
                    grad_x = (
                        ctx.words.packed_mm(
                            grad_output,
                            bdata,
                            bscales,
                            ctx.global_scale,
                            offs,
                            ctx.fmt,
                            ctx.interleave,
                            transpose=True,
                        )
                        if ctx.needs_input_grad[0]
                        else None
                    )
                    return (grad_x,) + (None,) * 13

            cls._function = PackedFunction.apply
        return cls._function(*args)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--layers",
        default="0,20",
        help="Explicit supported checkpoint layers; default: NVFP4 0, MXFP8 20",
    )
    parser.add_argument("--max-routed-assignments", type=int, default=512)
    parser.add_argument("--validation-rows", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "training_args",
        nargs=argparse.REMAINDER,
        help="Official Halo SFT args after `--`",
    )
    options, extra = parser.parse_known_args()
    training_args = list(options.training_args) or extra
    if training_args and training_args[0] == "--":
        training_args = training_args[1:]
    if not training_args:
        parser.error("Pass the official SFT config/arguments after `--`.")
    options.layers = tuple(int(v) for v in options.layers.split(",") if v)
    if not options.layers or set(options.layers) - {0, 20}:
        parser.error(
            "Only pinned packed-format layers 0 (NVFP4) and 20 (MXFP8) are supported."
        )
    if (
        options.max_routed_assignments <= 0
        or options.validation_rows <= 0
        or options.sequence_length <= 0
    ):
        parser.error("row limits must be positive")
    if (
        not options.repo_root.is_dir()
        or not (options.repo_root / "scripts/training/sft.py").is_file()
    ):
        parser.error(f"Pinned Halo checkout not found: {options.repo_root}")
    options.words = _load_words(options.repo_root)
    sys.path.insert(0, str(options.repo_root))

    from types import SimpleNamespace
    import yaml
    from transformers import Trainer, TrainerCallback

    usage = {}
    if len(training_args) != 1:
        parser.error("Expected a resolved training YAML")
    config = yaml.safe_load(Path(training_args[0]).read_text())
    assert config["max_steps"] == 1 and config["max_length"] == options.sequence_length
    assert (
        config["per_device_train_batch_size"] == 1
        and config["gradient_accumulation_steps"] == 1
    )

    class Install(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            _install_after_model_load(model, SimpleNamespace(**config), options, usage)

    original_run = Trainer.train

    def run_and_verify(self, *args, **kwargs):
        self.add_callback(Install())
        result = original_run(self, *args, **kwargs)
        expected = usage.get("installed", [])
        if not expected:
            raise RuntimeError(
                "Training completed without installing any packed diagnostic projections"
            )
        missed = {
            (entry["layer"], projection): usage[(entry["layer"], projection)]
            for entry in expected
            for projection in entry["projections"]
            if any(
                options.sequence_length * 8
                not in usage[(entry["layer"], projection)][direction]
                for direction in ("forward_by_rows", "dx_by_rows")
            )
        }
        summary = {
            str(key): value for key, value in usage.items() if isinstance(key, tuple)
        }
        print(
            json.dumps(
                {
                    "phase": "training_usage",
                    "calls": summary,
                    "missing_forward_paths": [str(k) for k in missed],
                    "total_packed_dx_calls": sum(
                        value["packed_dx_calls"] for value in summary.values()
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        gradient_calls = sum(value["packed_dx_calls"] for value in summary.values())
        if missed or gradient_calls == 0:
            raise RuntimeError(
                f"Packed training probe did not cover all forwards or any activation gradient: "
                f"missing forwards={list(missed)}, packed dX calls={gradient_calls}; "
                "increase --sequence-length or routed assignment cap"
            )
        return result

    Trainer.train = run_and_verify
    sft = options.repo_root / "scripts/training/sft.py"
    sys.argv = [str(sft), *training_args]
    runpy.run_path(str(sft), run_name="__main__")


if __name__ == "__main__":
    _main()
