"""Measure gaps before launches of direct-copy and BF16-copy kernels in a saved Nsight step."""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1]).resolve()
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
    start, end = db.execute(
        "select start,end from NVTX_EVENTS where text='halo.official.step.6' and end is not null"
    ).fetchone()
    apis = dict(db.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME"))
    events = list(db.execute(
        "select k.start,k.end,k.correlationId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id=k.demangledName where k.start<? and k.end>?", (end, start)
    ))
    for table in ["CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"]:
        if db.execute("select 1 from sqlite_master where name=?", (table,)).fetchone():
            events.extend((a,b,c,table) for a,b,c in db.execute(
                f"select start,end,correlationId from {table} where start<? and end>?",(end,start)))
    totals = {}
    previous = start
    for a,b,c,symbol in sorted(events):
        family = next((name for name in ["direct_copy_kernel_cuda", "bfloat16_copy_kernel_cuda"]
                       if name in symbol), "other")
        counter = totals.setdefault(family, Counter())
        counter["calls"] += 1
        counter["summed_activity_ns"] += min(b,end) - max(a,start)
        if a > previous and c in apis:
            counter["idle_before_correlated_api_ns"] += max(0, min(apis[c], a) - previous)
        previous = max(previous, b)
    print(json.dumps({"step":6, "wall_ns":end-start, "families":totals},indent=2))
