"""Compare paired diagnostics with the identical 25-step row recorder."""
import json
from pathlib import Path
import re
import statistics
import sys
import yaml

root=Path(sys.argv[1])
arms={}
records={}
for name in ("bf16","packed"):
    folder=root/name
    rec=json.loads((folder/"recording.json").read_text())
    residency=json.loads((folder/"residency.json").read_text())
    config = yaml.safe_load((folder / "config.yaml").read_text())
    step_tokens = config["per_device_train_batch_size"] * config["max_length"]
    assert rec["num_steps"] == 25 and rec["steady_tokens"] == 20 * step_tokens
    assert rec["tokens_per_step_list"] == [step_tokens] * 25
    assert rec["stepped_parameters"]["0"]==[240]*25
    assert rec["world_size"]==1
    log_path = folder / "training.log"
    if not log_path.exists():
        log_path = folder / "retention.txt"
    log = log_path.read_text()
    records[name]=rec
    arms[name]={"ready_gib":residency["ready_bytes"]/2**30,"loaded_gib":residency["loaded_bytes"]/2**30,
                "peak_allocated_gib":rec["peak_mem_allocated_gib"], "peak_reserved_gib":rec["peak_mem_reserved_gib"],
                "rate":rec["tokens_per_second_per_gpu"], "median_step_ms":1000*statistics.median(rec["step_times_s"][5:]),
                "reused":[list(map(int,p)) for p in re.findall(r"reused (\d+) of (\d+) decoder invocations at step (\d+)",log)]}
    if not arms[name]["reused"]:
        arms[name]["reuse_observed"] = False
a,b=records.values()
print(json.dumps({"arms":arms,"ratio":arms["packed"]["rate"]/arms["bf16"]["rate"],
  "equal":{k:a[k]==b[k] for k in ("losses","grad_norms","batch_digests","layout_digests","stepped_parameters","data_verification","order_verification")},
  "max_abs_loss_diff":max(abs(x-y) for x,y in zip(a["losses"],b["losses"])),
  "max_abs_grad_norm_diff":max(abs(x-y) for x,y in zip(a["grad_norms"],b["grad_norms"]))},indent=2))
