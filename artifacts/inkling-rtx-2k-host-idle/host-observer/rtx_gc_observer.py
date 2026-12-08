"""Observe Python cyclic GC events during otherwise ordinary Halo SFT steps."""
import gc
import json
from pathlib import Path
import runpy
import sys
import time

from transformers import Trainer, TrainerCallback


class Observer(TrainerCallback):
    def __init__(self):
        self.step = 0
        self.events = []
        self.steps = []
        self.starts = {}

    def observe(self, phase, info):
        now = time.perf_counter_ns()
        generation = info["generation"]
        if phase == "start":
            self.starts[generation] = now
        elif generation in self.starts:
            self.events.append(dict(step=self.step, generation=generation, start=self.starts.pop(generation),
                                    stop=now, collected=info["collected"], uncollectable=info["uncollectable"]))

    def on_train_begin(self, *args, **kwargs):
        gc.callbacks.append(self.observe)

    def on_step_begin(self, args, state, control, **kwargs):
        self.step = state.global_step + 1
        self.start = time.perf_counter_ns()

    def on_step_end(self, args, state, control, **kwargs):
        self.steps.append(dict(step=self.step, start=self.start, stop=time.perf_counter_ns()))
        self.step = 0

    def finish(self, path):
        if self.observe in gc.callbacks:
            gc.callbacks.remove(self.observe)
        path.write_text(json.dumps(dict(threshold=gc.get_threshold(), python=sys.version,
                                        steps=self.steps, events=self.events),indent=2)+"\n")


if __name__ == "__main__":
    config, dest = sys.argv[1:]
    original = Trainer.train
    observer = Observer()
    def train(self, *args, **kwargs):
        self.add_callback(observer)
        return original(self,*args,**kwargs)
    Trainer.train = train
    try:
        sys.argv=["scripts/training/sft.py",config]
        runpy.run_path(sys.argv[0],run_name="__main__")
    finally:
        Trainer.train=original
        observer.finish(Path(dest))
