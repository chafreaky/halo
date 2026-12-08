"""Use the unmodified official recorder for a BF16 control and a two-layer packed-only diagnostic."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import torch
import yaml
from transformers import Trainer, TrainerCallback
import rtx_packed_training_probe as probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("bf16", "packed"))
    p.add_argument("config", type=Path)
    args = p.parse_args()
    run_dir = args.config.parent
    config = yaml.safe_load(args.config.read_text())
    assert (
        config["max_steps"],
        config["max_length"],
        config["per_device_train_batch_size"],
    ) in {(25, 2048, 1), (25, 2048, 5)}
    routed_rows = config["max_length"] * config["per_device_train_batch_size"] * 8
    assert config["save_strategy"] == "no"
    repo = Path.cwd()
    options = SimpleNamespace(
        words=probe._load_words(repo),
        snapshot=probe.DEFAULT_SNAPSHOT,
        seed=12345,
        layers=(0, 20),
        # Halo additionally warms the grouped kernel at 129 rows per expert.
        max_routed_assignments=max(128 * 129, routed_rows),
        validation_rows=256,
        release_bf16=True,
    )
    usage = {"released_refs": [], "released_bytes": 0, "packed_bytes": 0}
    metrics = {}

    class Residency(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            torch.cuda.synchronize()
            metrics["loaded_bytes"] = torch.cuda.memory_allocated()
            if options.release_bf16 and arm == "packed":
                probe._install_after_model_load(
                    model, SimpleNamespace(**config), options, usage
                )
            torch.cuda.synchronize()
            metrics.update(
                ready_bytes=torch.cuda.memory_allocated(),
                released_bf16_bytes=usage["released_bytes"],
                packed_bytes=usage["packed_bytes"],
                surviving_bf16_parameters=sum(
                    ref() is not None for ref in usage["released_refs"]
                ),
            )
            if arm == "packed":
                assert (
                    len(usage["released_refs"]) == 4
                    and metrics["surviving_bf16_parameters"] == 0
                ), metrics
            print("RESIDENCY", json.dumps(metrics), flush=True)
            (run_dir / "residency.json").write_text(json.dumps(metrics, indent=2))
            torch.cuda.reset_peak_memory_stats()

        def on_train_end(self, *a, **kw):
            if arm == "packed":
                counters = {str(k): v for k, v in usage.items() if isinstance(k, tuple)}
                assert len(counters) == 4
                assert all(
                    v["forward_by_rows"].get(routed_rows, 0) >= 25
                    and v["dx_by_rows"].get(routed_rows, 0) >= 25
                    and v["bf16_fallback_calls"] == 0
                    for v in counters.values()
                ), counters
                metrics["calls"] = counters
            (run_dir / "residency.json").write_text(
                json.dumps(metrics, indent=2) + "\n"
            )

    arm = args.arm
    original = Trainer.train

    def train(self, *a, **kw):
        self.add_callback(Residency())
        return original(self, *a, **kw)

    Trainer.train = train
    recorder = repo / "scripts/benchmarks/reference/recording.py"
    os.environ.update(
        REF_OUT=str(run_dir / "recording.json"),
        REF_CANON=str(Path(config["dataset"]).parent / "canonical.jsonl"),
    )
    sys.argv = [str(recorder), "scripts/training/sft.py", str(args.config)]
    runpy.run_path(str(recorder), run_name="__main__")


if __name__ == "__main__":
    main()
