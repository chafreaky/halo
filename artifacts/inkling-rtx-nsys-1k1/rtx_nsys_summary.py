"""Summarize one bounded Nsight capture, using the NVTX training step as its wall-time window."""
from pathlib import Path
import collections
import json
import sqlite3
import sys


def union_length(intervals):
    total = 0
    right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(right, start))
        right = max(right, end)
    return total


def analyze(path):
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        names = dict(db.execute("select id,value from StringIds"))
        ranges = db.execute("select start,end,text,textId from NVTX_EVENTS where end is not null").fetchall()
        (left,right), = [(start,end) for start,end,text,idx in ranges if (text or names.get(idx))=="halo.official.step.6"]
        by_kernel = collections.defaultdict(list)
        intervals = []
        for start,end,name in db.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where start<? and end>?",(right,left)):
            start,end = max(start,left),min(end,right)
            intervals.append((start,end))
            by_kernel[names[name]].append(end-start)
        if not intervals:
            raise ValueError(f"No traced CUDA kernels in {path}")
        families = collections.defaultdict(float)
        for name,durations in by_kernel.items():
            category = next((key for key,terms in [
                ("grouped expert GEMM",("_grouped_mm_kernel",)),
                ("FlexAttention",("flex_attention",)),
                ("block residual",("block_residual","_block_attn")),
                ("other GEMM",("gemm","Gemm","cutlass","Cutlass","xmma")),
                ("other Triton",("triton","_kernel")),
            ] if any(t in name for t in terms)), "other CUDA kernels")
            families[category]+=sum(durations)/1e6
        wall=(right-left)/1e6
        busy=union_length(intervals)/1e6
        all_activity=intervals.copy()
        tables={x[0] for x in db.execute("select name from sqlite_master")}
        for table in ("CUPTI_ACTIVITY_KIND_MEMSET","CUPTI_ACTIVITY_KIND_MEMCPY"):
            if table in tables:
                all_activity.extend((max(start,left),min(end,right)) for start,end in db.execute(f"select start,end from {table} where start<? and end>?",(right,left)))
        top=sorted(((k,sum(v)/1e6,len(v)) for k,v in by_kernel.items()),key=lambda x:-x[1])[:25]
        return {"step":6,"wall_ms":wall,"kernel_busy_union_ms":busy,
                "idle_vs_traced_kernels_copies_and_memsets_ms":wall-union_length(all_activity)/1e6,
                "kernel_calls":len(intervals),"summed_kernel_ms_by_family":families,"top_kernels":top}


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    summary = analyze(path)
    (path.parent/"nsys-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
