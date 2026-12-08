"""Compare the 25-step paired gate-gradient runs and check both against archived stock."""
from pathlib import Path
import json
import re
import statistics
import sys

from scripts.benchmarks.reference.judging import (
    _digest_and_order_checks, check_finite_losses, check_loss_band, check_step1_loss, check_update,
)
from scripts.benchmarks.reference.rows import load_rows


def read(path):
    return json.loads(path.read_text())


def verify(run):
    stock = [read(run.parent/"rtx-stock-d1828363-01"/"official"/"2048x5"/f"base-{n}"/"recording.json") for n in (1,2,3)]
    floor = load_rows()["inkling2-mini-sft-lora-1gpu"].get("loss_band_floor",{}).get("2048x5")
    arms = {}
    recs = []
    for arm in ("baseline","split_cast"):
        folder = run/arm
        rec = read(folder/"recording.json")
        assert rec["num_steps"] == 25 and rec["world_size"] == 1 and rec["steady_tokens"] == 204800
        assert rec["stepped_parameters"]["0"] == [240]*25
        checks = _digest_and_order_checks(stock,[rec])
        checks.update(finite=check_finite_losses(stock,[rec]),
                      step1=check_step1_loss([r["losses"][0] for r in stock],[rec["losses"][0]]),
                      loss_band=check_loss_band([r["losses"] for r in stock],rec["losses"],floor),
                      update=check_update(stock,[rec]))
        recs.append(rec)
        log = (folder/"training.log").read_text()
        arms[arm] = dict(rate=rec["tokens_per_second_per_gpu"],median_step_ms=1000*statistics.median(rec["step_times_s"][5:]),
                         peak_gib=rec["peak_mem_allocated_gib"],checks={k:v["pass"] for k,v in checks.items()},
                         calls=read(folder/"gate-calls.json"),
                         retention=re.findall(r"reused (\d+) of (\d+) decoder invocations at step (\d+)",log))
    equal = {k:recs[0][k]==recs[1][k] for k in ("losses","grad_norms","batch_digests","layout_digests","stepped_parameters","data_verification","order_verification")}
    return {"arms":arms,"equal":equal,"ratio":arms["split_cast"]["rate"]/arms["baseline"]["rate"]}

if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
