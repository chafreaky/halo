"""Classify each copy kernel by scopes active on its launching CPU thread."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import sys


def summarize(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    left,right = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='halo.official.step.15'").fetchone()
    ranges = defaultdict(list)
    for a,b,tid,t,i in db.execute("SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label = t or strings.get(i,"")
        if label.startswith(("halo.module.","halo.node.","halo.trainer.")):
            ranges[tid].append((a,b,label))
    api = {c:(t,tid) for c,t,tid in db.execute("SELECT correlationId,start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    launches = defaultdict(list)
    for a,b,c,d in db.execute("SELECT start,end,correlationId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",(left,right)):
        name = strings[d]
        if not ("direct_copy_kernel_cuda" in name or "bfloat16_copy_kernel_cuda" in name):
            continue
        time,tid = api[c]
        launches[tid].append((time,min(b,right)-max(a,left)))
    db.close()
    totals, nodes, details, counts = Counter(),Counter(),Counter(),Counter()
    for tid, calls in launches.items():
        spans = sorted(ranges[tid])
        j = 0
        active = []
        for t, ns in sorted(calls):
            while j<len(spans) and spans[j][0]<=t:
                active.append(spans[j]); j+=1
            active = [s for s in active if s[1]>t]
            labels = [s[2] for s in sorted(active,key=lambda s:s[1]-s[0])]
            node = next((n.removeprefix("halo.node.") for n in labels if n.startswith("halo.node.")),None)
            if any(n.startswith("halo.module.") for n in labels):
                totals["inside_module"] += ns
                continue
            if node:
                kind = node.split("|")[0]
                totals["outside_module_with_node"] += ns
                nodes[kind] += ns
                details[node] += ns
                counts[node] += 1
            else:
                totals["outside_module_without_node"] += ns
                phase = next((s for s in labels if s.startswith("halo.trainer.")),"outside training_step")
                details[phase] += ns
                counts[phase] += 1
    return {"wall_ms":(right-left)/1e6,"copy_ms":sum(totals.values())/1e6,
            "totals_ms":{k:v/1e6 for k,v in totals.items()},"outside_by_node_ms":{k:v/1e6 for k,v in nodes.most_common()},
            "outside_detail":[{"label":k,"ms":v/1e6,"calls":counts[k]} for k,v in details.most_common()]}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
