"""Split gaps in GPU work by whether a correlated launch API had started yet."""
import collections
import json
from pathlib import Path
import sqlite3
import sys

p=Path(sys.argv[1]).resolve()
with sqlite3.connect(p.as_uri()+"?mode=ro",uri=True) as db:
    left,right=db.execute("select start,end from NVTX_EVENTS where text=? and end is not null",("halo.official.step.6",)).fetchone()
    ids=dict(db.execute("select id,value from StringIds"))
    runtime={corr:(start,end,ids[n]) for start,end,corr,n in db.execute("select start,end,correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
    intervals=[(start,end,corr,ids[short]) for start,end,corr,short in db.execute("select start,end,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL where start<? and end>?",(right,left))]
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET"):
        if db.execute("select 1 from sqlite_master where name=?",(table,)).fetchone():
            intervals.extend((a,b,c,table) for a,b,c in db.execute(f"select start,end,correlationId from {table} where start<? and end>?",(right,left)))
    last=left
    sums=collections.Counter()
    next_kernel=collections.Counter()
    lengths=[]
    matched=0
    for start,end,corr,symbol in sorted(intervals):
        start,end=max(start,left),min(end,right)
        if start>last:
            gap=start-last
            lengths.append(gap)
            if corr in runtime:
                matched+=1
                before=min(gap,max(0,runtime[corr][0]-last))
                sums["before_correlated_api_started_ms"]+=before/1e6
                sums["after_correlated_api_started_ms"]+=(gap-before)/1e6
                next_kernel[symbol]+=before/1e6
            else:
                sums["unmatched_ms"]+=gap/1e6
        last=max(end,last)
    sums["after_last_traced_gpu_activity_ms"]=(right-last)/1e6
    out={"wall_ms":(right-left)/1e6,"gaps":len(lengths),"api_matched_gaps":matched,"gap_split_ms":sums,
         "largest_gap_ms":max(lengths)/1e6,"pre_launch_gap_ms_by_next_kernel":dict(next_kernel.most_common(10)),
         "method":"Gaps are in the union of kernels, copies, and memsets. For each next activity, time before its correlated launch API starts is counted separately. This is observed timing in a traced step, not a prediction of graph speedup."}
    print(json.dumps(out,indent=2))
    (p.parent/"launch-gaps.json").write_text(json.dumps(out,indent=2)+"\n")
