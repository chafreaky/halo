import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys

import torch
from halo.kernels.chunked_frozen_head_ce import chunked_frozen_head_cross_entropy as candidate

out = Path(sys.argv[1])
source = subprocess.check_output(["git","show","b5f53880:halo/kernels/chunked_frozen_head_ce.py"],text=True)
old_path=Path("/tmp/previous_head.py")
old_path.write_text(source)
spec=importlib.util.spec_from_file_location("previous_head",old_path)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
torch.manual_seed(2341)
device="cuda"
weight=torch.empty((200058,2304),dtype=torch.bfloat16,device=device).normal_(std=0.024)
results=[]
for tokens in (1024,8192):
    x=torch.randn(1,tokens,2304,dtype=torch.bfloat16,device=device,requires_grad=True)
    y=torch.randint(0,weight.shape[0],(1,tokens),device=device)
    y[:,::4]=-100
    denom=(y[:,1:]!=-100).sum()
    reference=None
    for name,func,chunk in [("previous",old.chunked_frozen_head_cross_entropy,128)]+[("candidate",candidate,n) for n in (128,256,512,1024)]:
        times=[]
        for i in range(4):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record()
            loss,entropy,acc=func(x,weight,y,chunk_size=chunk,softcap=30.,shift_labels=True,num_items_in_batch=denom,metric_semantics="liger_mutated_input")
            dx,=torch.autograd.grad(loss,x)
            end.record()
            end.synchronize()
            if i: times.append(start.elapsed_time(end))
        values=[float(z.detach()) for z in (loss,entropy,acc)]
        if reference is None:
            reference=(values,dx.clone())
        else:
            torch.testing.assert_close(torch.tensor(values),torch.tensor(reference[0]),rtol=5e-4,atol=3e-5)
            torch.testing.assert_close(dx,reference[1],rtol=2e-2,atol=5e-6)
        result=dict(tokens=tokens,implementation=name,chunk=chunk,milliseconds=times,median_ms=statistics.median(times),peak_gib=torch.cuda.max_memory_allocated()/2**30,values=values,dx_max_abs=float((dx-reference[1]).abs().max()))
        print(result,flush=True)
        results.append(result)
        out.write_text(json.dumps(results,indent=2))
