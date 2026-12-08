"""Run the checkpoint recorder with one selected gate-pair VJP implementation."""
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import sys
import yaml
from halo.kernels.inkling_gate_pair import _PackPair
from rtx_gate_grad_layout import fused_halves, contiguous_halves

arm, config_path = sys.argv[1:]
cfg = yaml.safe_load(Path(config_path).read_text())
assert (cfg["max_steps"],cfg["max_length"],cfg["per_device_train_batch_size"]) == (25,2048,5)
output = Path(config_path).parent
baseline = _PackPair.backward
calls = Counter()


def measured(ctx, grad):
    calls[str((tuple(grad.shape),grad.is_contiguous()))] += 1
    if arm == "baseline":
        return baseline(ctx,grad)
    return {"split_cast":contiguous_halves,"fused_split_cast":fused_halves}[arm](grad)


_PackPair.backward = staticmethod(measured)
os.environ.update(REF_OUT=str(output/"recording.json"),REF_CANON=str(Path(cfg["dataset"]).parent/"canonical.jsonl"))
recorder = "scripts/benchmarks/reference/recording.py"
sys.argv = [recorder,"scripts/training/sft.py",config_path]
runpy.run_path(recorder,run_name="__main__")
assert calls[str(((5,2048,4608),True))] >= 25
(output/"gate-calls.json").write_text(json.dumps(calls,indent=2)+"\n")
