"""Export the existing Halo planner's measured bytes, admission and allocator peaks."""
import json
from pathlib import Path
import runpy
import sys
import torch
from halo.callbacks.inkling2_retained_layers import InklingRetainedLayersCallback as Planner

cfg = Path(sys.argv[1])
original = Planner.on_step_end
report = []

def observed(self,args,state,control,**kwargs):
    active = self.active
    phase = self.phase
    result = original(self,args,state,control,**kwargs)
    if active:
        _,total=torch.cuda.mem_get_info()
        report.append(dict(step=state.global_step,phase=phase,device_bytes=total,limit=self.limit,
                           baseline=self.baseline,tape_bytes=[cost for _,cost in self.measured],
                           admitted=sorted(self.admitted),reuse=self.last_count,
                           peak_allocated=torch.cuda.max_memory_allocated(),
                           peak_reserved=torch.cuda.max_memory_reserved()))
        (cfg.parent/"bytes.json").write_text(json.dumps(report,indent=2)+"\n")
    return result

Planner.on_step_end=observed
sys.argv=["scripts/training/sft.py",str(cfg)]
runpy.run_path(sys.argv[0],run_name="__main__")
assert len(report[-1]["tape_bytes"])==48 and report[-1]["reuse"] is not None
