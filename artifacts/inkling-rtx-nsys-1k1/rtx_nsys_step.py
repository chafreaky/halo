"""Collect the sixth training step through Nsight without installing decoder or autograd hooks."""
import hashlib
import json
from pathlib import Path
import functools
import runpy
import sys
import torch
from transformers import Trainer, TrainerCallback


class Capture(TrainerCallback):
    def on_train_begin(self, args, state, control, model, **kwargs):
        # Hash the loaded EP1 reference before tracing, preserving the trained module and optimizer.
        samples = {}
        for name, param in model.named_parameters():
            for layer in (0,20):
                for field in ("gate_up_proj","down_proj"):
                    if name.endswith(f".layers.{layer}.mlp.{field}"):
                        word_row = param.detach()[0, :, 0].contiguous().view(torch.int16).cpu()
                        digest = hashlib.sha256(word_row.numpy().tobytes()).hexdigest()
                        samples[f"{layer}.{field}"] = {"shape":list(param.shape), "row_words":len(word_row), "sha256":digest}
        self.oracle_path.write_text(json.dumps(samples,indent=2)+"\n")

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == 5:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push("halo.official.step.6")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 6:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()


if __name__ == "__main__":
    config = sys.argv[1]
    original = Trainer.train

    @functools.wraps(original)
    def train(self, *args, **kwargs):
        callback = Capture()
        callback.oracle_path = Path(config).parent / "loaded-expert-rows.json"
        self.add_callback(callback)
        return original(self, *args, **kwargs)

    Trainer.train = train
    sys.argv = ["scripts/training/sft.py", config]
    runpy.run_path(sys.argv[0], run_name="__main__")
