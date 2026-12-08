"""Capture one training step and bracket Python work that can precede CUDA launches."""

import os
import functools
import gc
import hashlib
import json
import runpy
import sys
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback


CAPTURE_STEP = int(os.environ.get("HALO_NSYS_CAPTURE_STEP", "6"))


class _NsysInstrumentation:
    def __init__(self):
        self.active = False
        self.profiler_active = False
        self.step_range_active = False
        self.gc_ranges = []
        self.restores = []
        self.module_monitor = None
        self.gc_callback = self._gc_callback

    def _push(self, label):
        torch.cuda.nvtx.range_push(label)

    @staticmethod
    def _pop():
        torch.cuda.nvtx.range_pop()

    def _phase(self, label, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if not self.active:
                return function(*args, **kwargs)
            self._push(label)
            try:
                return function(*args, **kwargs)
            finally:
                self._pop()

        return wrapped

    def _patch(self, owner, name, label):
        original = getattr(owner, name, None)
        if not callable(original):
            return
        setattr(owner, name, self._phase(label, original))
        self.restores.append((owner, name, original))

    def install(self):
        from halo.callbacks import inkling2_retained_layers
        if os.environ.get("HALO_NSYS_BACKWARD_RANGES") == "1":
            from rtx_autograd_ranges import enable
            self.restores.extend(enable(lambda: self.active, self._push, self._pop))

        self._patch(
            inkling2_retained_layers,
            "_layer_state",
            "halo.python.retained_layers.layer_state",
        )
        self._patch(
            inkling2_retained_layers,
            "_signature",
            "halo.python.retained_layers.signature",
        )
        for name, label in (
            ("_prepare_inputs", "halo.trainer.prepare_inputs"),
            ("compute_loss", "halo.trainer.compute_loss"),
            ("training_step", "halo.trainer.training_step"),
        ):
            self._patch(Trainer, name, label)
        if self.gc_callback not in gc.callbacks:
            gc.callbacks.append(self.gc_callback)

    def _gc_callback(self, phase, info):
        if phase == "start":
            if self.active:
                generation = info.get("generation", "unknown")
                self._push(f"halo.python.gc.generation_{generation}")
                self.gc_ranges.append(True)
        elif phase == "stop" and self.gc_ranges:
            self.gc_ranges.pop()
            self._pop()

    def prepare_module_ranges(self, model):
        from collections import defaultdict
        labels = defaultdict(set)
        for cls in {type(m) for m in model.modules()}:
            code = getattr(vars(cls).get("forward"), "__code__", None)
            if cls.__name__.startswith("Inkling2Loop") and code is not None:
                labels[code].add(cls.__name__)
        labels = {code: "halo.module." + next(iter(names)) for code, names in labels.items() if len(names) == 1}
        monitor = sys.monitoring
        tool = next(i for i in range(6) if monitor.get_tool(i) is None)
        monitor.use_tool_id(tool, "Halo Nsight module ranges")
        monitor.register_callback(tool, monitor.events.PY_START, lambda code, offset: self._push(labels[code]))
        monitor.register_callback(tool, monitor.events.PY_RETURN, lambda code, offset, value: self._pop())
        self.module_monitor = tool, labels

    def module_events(self, active):
        if self.module_monitor:
            tool, labels = self.module_monitor
            events = sys.monitoring.events
            for code in labels:
                sys.monitoring.set_local_events(tool, code, events.PY_START | events.PY_RETURN if active else 0)

    def start_capture(self):
        if self.profiler_active:
            return
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        self.profiler_active = True
        self.active = True
        self._push(f"halo.official.step.{CAPTURE_STEP}")
        self.step_range_active = True
        self.module_events(True)

    def stop_capture(self):
        if not self.profiler_active:
            return
        error = None
        try:
            torch.cuda.synchronize()
        except RuntimeError as exc:
            error = exc
        finally:
            self.module_events(False)
            self.active = False
            try:
                while self.gc_ranges:
                    self.gc_ranges.pop()
                    self._pop()
                if self.step_range_active:
                    self._pop()
                    self.step_range_active = False
            finally:
                try:
                    torch.cuda.profiler.stop()
                finally:
                    self.profiler_active = False
        if error is not None:
            raise error

    def cleanup(self):
        try:
            self.stop_capture()
        except RuntimeError:
            self.module_events(False)
            self.active = False
            self.profiler_active = False
        finally:
            if self.gc_callback in gc.callbacks:
                gc.callbacks.remove(self.gc_callback)
            for owner, name, original in reversed(self.restores):
                setattr(owner, name, original)
            self.restores.clear()


class Capture(TrainerCallback):
    def __init__(self, instrumentation):
        self.instrumentation = instrumentation

    def on_train_begin(self, args, state, control, model, **kwargs):
        if os.environ.get("HALO_NSYS_MODULE_RANGES") == "1":
            self.instrumentation.prepare_module_ranges(model)
        samples = {}
        for name, param in model.named_parameters():
            for layer in (0, 20):
                for field in ("gate_up_proj", "down_proj"):
                    if name.endswith(f".layers.{layer}.mlp.{field}"):
                        word_row = (
                            param.detach()[0, :, 0].contiguous().view(torch.int16).cpu()
                        )
                        digest = hashlib.sha256(word_row.numpy().tobytes()).hexdigest()
                        samples[f"{layer}.{field}"] = {
                            "shape": list(param.shape),
                            "row_words": len(word_row),
                            "sha256": digest,
                        }
        self.oracle_path.write_text(json.dumps(samples, indent=2) + "\n")

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == CAPTURE_STEP - 1:
            self.instrumentation.start_capture()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == CAPTURE_STEP:
            self.instrumentation.stop_capture()

    def on_train_end(self, args, state, control, **kwargs):
        self.instrumentation.stop_capture()

    def on_exception(self, args, state, control, **kwargs):
        self.instrumentation.stop_capture()


if __name__ == "__main__":
    config = sys.argv[1]
    original_train = Trainer.train

    @functools.wraps(original_train)
    def train(self, *args, **kwargs):
        instrumentation = _NsysInstrumentation()
        callback = Capture(instrumentation)
        callback.oracle_path = Path(config).parent / "loaded-expert-rows.json"
        try:
            instrumentation.install()
            self.add_callback(callback)
            return original_train(self, *args, **kwargs)
        finally:
            instrumentation.cleanup()

    Trainer.train = train
    sys.argv = ["scripts/training/sft.py", config]
    runpy.run_path(sys.argv[0], run_name="__main__")
