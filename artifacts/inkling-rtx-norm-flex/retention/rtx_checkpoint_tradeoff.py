"""Apply a diagnostic text-decoder checkpoint policy before running the unchanged recording harness."""
import os
import sys
from pathlib import Path
import runpy
from transformers import TrainerCallback
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, plan_layers
import halo.entrypoints.script as entry

class ExperimentPolicy(TrainerCallback):
    def on_train_begin(self, args, state, control, model, **kwargs):
        layers = plan_layers(model)
        if not layers or not all(layer.gradient_checkpointing for layer in layers):
            raise RuntimeError("Expected every text decoder layer to start checkpointed")
        every = int(os.environ["EXPERIMENT_CHECKPOINT_INTERVAL"])
        count = apply_checkpointing_policy(model,every)
        print(f"Diagnostic decoder policy: {count}/{len(layers)} physical layers checkpointed",flush=True)

build = entry.configure_balancing_and_build_callbacks
def callbacks(*args, **kwargs):
    return [*build(*args,**kwargs), ExperimentPolicy()]
entry.configure_balancing_and_build_callbacks=callbacks
config = sys.argv[1]
recording = Path("scripts/benchmarks/reference/recording.py")
sys.argv=[str(recording),"scripts/training/sft.py",config]
runpy.run_path(str(recording),run_name="__main__")
