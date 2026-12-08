"""Account for GPU kernels launched from checkpoint backward before nested gradient evaluation."""
from bisect import bisect_right
from collections import Counter,defaultdict
from pathlib import Path
import json,sqlite3,sys

def report(path):
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    nodes=list(db.execute("select start,end,globalTid,text from NVTX_EVENTS where text like 'halo.node.%' and end is not null order by start"))
    by_thread=defaultdict(list)
    for a,b,t,n in nodes: by_thread[t].append((a,b,n))
    phases=defaultdict(list)
    summary=[]
    for a,b,t,n in nodes:
        if not n.startswith("halo.node.CheckpointFunctionBackward|"): continue
        ends=[x for x,y,label in by_thread[t] if a<x<=y<=b and not label.startswith("halo.node.CheckpointFunctionBackward|")]
        phases[t].append((a,min(ends,default=b),len(summary)))
        summary.append(Counter())
    timeline={t:[a for a,b,i in events] for t,events in phases.items()}
    api={c:(t,tid) for c,t,tid in db.execute("select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")}
    ids=dict(db.execute("select id,value from StringIds"))
    for a,b,c,n in db.execute("select start,end,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
        if c not in api:continue
        t,tid=api[c]
        i=bisect_right(timeline.get(tid,[]),t)-1
        if i<0:continue
        _,end,k=phases[tid][i]
        if t<end: summary[k][ids[n]]+=(b-a)/1e6
    replay=[x for x in summary if x["_grouped_mm_kernel"]>0]
    total=Counter()
    for x in replay:total.update(x)
    return {"checkpoints":len(summary),"with_expert_forward":len(replay),"summed_kernel_ms":sum(total.values()),"by_symbol_ms":dict(total.most_common()),"per_replay_ms":[sum(x.values()) for x in replay]}
if __name__=="__main__": print(json.dumps(report(Path(sys.argv[1])),indent=2))
