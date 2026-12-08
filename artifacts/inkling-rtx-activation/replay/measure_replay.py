"""Diagnostic-only: measure each checkpoint replay's CUDA time and distinct temporary saved bytes."""
import argparse
import functools
import json
from pathlib import Path
import runpy
import sys
import torch
from transformers import Trainer, TrainerCallback
from torch.utils._pytree import tree_leaves

def storage(t):
    return (t.device.index, t.untyped_storage().data_ptr())

class ReplayMeasure(TrainerCallback):
    def __init__(self, output):
        self.output = output
        self.active = False
        self.records = []
        self.originals = []

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.persistent = {storage(t) for t in (*model.parameters(), *model.buffers()) if t.is_cuda}
        for name, layer in model.named_modules():
            cls = type(layer).__name__
            if not (cls.startswith("Inkling2Loop") and cls.endswith("DecoderLayer") and getattr(layer,"gradient_checkpointing",False)):
                continue
            original = layer._gradient_checkpointing_func
            self.originals.append((layer, original))
            def instrument_checkpoint(checkpoint, name, cls):
                @functools.wraps(checkpoint)
                def measured_checkpoint(function, *args, **kwargs):
                    return checkpoint(self.instrument(function, name, cls), *args, **kwargs)
                return measured_checkpoint
            layer._gradient_checkpointing_func = instrument_checkpoint(original, name, cls)
        if not self.originals:
            raise RuntimeError("No checkpointed Inkling decoder layers were found")

    def instrument(self, original, name, cls):
        @functools.wraps(original)
        def measured(*args, **kwargs):
            from halo.models.gradient_checkpointing import in_backward_pass
            if not self.active or not in_backward_pass() or not torch.is_grad_enabled():
                return original(*args, **kwargs)
            excluded = {storage(t) for t in tree_leaves((args,kwargs)) if isinstance(t,torch.Tensor) and t.is_cuda}
            saved = {}
            def pack(t):
                if t.is_cuda:
                    ident=storage(t)
                    if ident not in self.persistent and ident not in excluded:
                        saved[ident] = t.untyped_storage().nbytes()
                return t.detach()
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t):
                out=original(*args,**kwargs)
            end.record()
            self.records.append((name,cls,begin,end,sum(saved.values()),len(saved)))
            return out
        return measured

    def on_step_begin(self,args,state,control,**kwargs):
        self.active = state.global_step == 3

    def on_step_end(self,args,state,control,**kwargs):
        if self.active:
            torch.cuda.synchronize()
            rows=[dict(module=n,kind=c,replay_ms=a.elapsed_time(b),distinct_extra_saved_bytes=s,storages=count)
                  for n,c,a,b,s,count in self.records]
            if not rows or not all(r["distinct_extra_saved_bytes"] > 0 for r in rows):
                raise RuntimeError("No gradient-enabled decoder replays recorded")
            self.output.write_text(json.dumps(rows,indent=2))
            self.active = False

    def on_train_end(self,args,state,control,**kwargs):
        for layer,original in self.originals:
            layer._gradient_checkpointing_func=original

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    original=Trainer.train
    @functools.wraps(original)
    def train(self,*args,**kwargs):
        self.add_callback(ReplayMeasure(a.output))
        return original(self,*args,**kwargs)
    Trainer.train=train
    sys.argv=["scripts/training/sft.py",str(a.config)]
    runpy.run_path(sys.argv[0],run_name="__main__")
