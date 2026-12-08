"""Optimistic screening model for additional whole-decoder tape retention."""
from itertools import accumulate
import json
from pathlib import Path
import sys

def model(measurement, replay, step_ms):
    measured = measurement[-1]
    costs = measured["tape_bytes"]
    selected = set(measured["admitted"])
    times = sorted(replay["per_replay_ms"],reverse=True)
    assert len(costs)==48 and len(times)==48-len(selected) and measured["reuse"]==len(selected)
    incremental = sorted(v for i,v in enumerate(costs) if i not in selected)
    assert min(incremental)>0
    running_cost = [0,*accumulate(incremental)]
    running_time = [0,*accumulate(times)]
    required = step_ms - step_ms/1.1
    n = next(i for i,t in enumerate(running_time) if t>=required)
    total = measured["device_bytes"]
    peak = measured["peak_allocated"]
    available = max(0,total-peak)
    scenarios = []
    for name,space in (("current planner ceiling",measured["limit"]-peak),("entire physical device",available)):
        count = max(i for i,c in enumerate(running_cost) if c<=max(0,space))
        saved = running_time[count]
        scenarios.append(dict(name=name,extra_gib=space/2**30,extra_calls=count,optimistic_saved_gpu_ms=saved,
                              projected_throughput_gain_pct=100*(step_ms/(step_ms-saved)-1)))
    return dict(target_saved_ms=required,minimum_extra_calls=n,cheapest_required_gib=running_cost[n]/2**30,
                physical_extra_gib=available/2**30,additional_gib_required_at_full_device=max(0,running_cost[n]-available)/2**30,
                all_calls_gib=sum(costs)/2**30,selected_calls_gib=sum(costs[i] for i in selected)/2**30,
                min_remaining_gib=incremental[0]/2**30,max_remaining_gib=incremental[-1]/2**30,scenarios=scenarios)

if __name__=="__main__":
    vals = [json.loads(Path(p).read_text()) for p in sys.argv[1:4]]
    print(json.dumps(model(vals[0],vals[1],vals[2]["arms"]["split_cast"]["median_step_ms"]),indent=2))
