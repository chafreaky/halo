"""Intersect GC timestamps with the benchmark's 20 measured steps."""
import json
from pathlib import Path
import statistics
import sys

data=json.loads(Path(sys.argv[1]).read_text())
assert [s["step"] for s in data["steps"]]==list(range(1,26))
assert all(e["stop"]>=e["start"] for e in data["events"])
steps=[]
for s in data["steps"]:
    groups={str(i):0.0 for i in range(3)}
    for e in data["events"]:
        groups[str(e["generation"])]+=max(0,min(s["stop"],e["stop"])-max(s["start"],e["start"]))/1e6
    steps.append({"step":s["step"],"step_ms":(s["stop"]-s["start"])/1e6,"gc_ms":groups})
timed=steps[5:]
# Include between-step time in the steady-window denominator.
l,r=data["steps"][5]["start"],data["steps"][-1]["stop"]
events=[e for e in data["events"] if e["start"]<r and e["stop"]>l]
duration_ms=(r-l)/1e6
by_gen={}
for gen in range(3):
    seen=[e for e in events if e["generation"]==gen]
    by_gen[str(gen)]={"collections":len(seen),"wall_ms":sum(min(e["stop"],r)-max(e["start"],l) for e in seen)/1e6,
                      "collected":sum(e["collected"] for e in seen)}
gc_ms=sum(v["wall_ms"] for v in by_gen.values())
print(json.dumps({"classification":"Trainer callback timing, host-only; measured span from step 6 begin through step 25 end",
                  "gc_thresholds":data["threshold"],"steady_window_ms":duration_ms,"gc_ms_by_generation":by_gen,
                  "gc_fraction":gc_ms/duration_ms,"optimistic_speedup_ceiling":duration_ms/(duration_ms-gc_ms),
                  "median_step_ms":statistics.median(s["step_ms"] for s in timed),"steps":steps},indent=2))
