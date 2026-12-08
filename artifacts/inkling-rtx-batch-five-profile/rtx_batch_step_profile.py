"""Attribute CUDA kernels to active forward-module ranges on their launching thread."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import sys


def union(intervals):
    right = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(right, a))
        right = max(right, b)
    return total


def milliseconds(counter):
    return {name: round(value / 1e6, 3) for name, value in counter.most_common()}


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    ranges = list(db.execute("SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL"))
    [(left, right)] = [(a,b) for a,b,tid,t,i in ranges if (t or strings.get(i,"")).startswith("halo.official.step.")]
    # Build a time index of the active modules. Push after popping ranges that end at the same time.
    events = defaultdict(list)
    for a,b,tid,t,i in ranges:
        label = t or strings.get(i,"")
        if label.startswith("halo.module.") and b > a:
            events[tid].extend([(a,1,-b,label),(b,0,-a,label)])
    indexes = {}
    for tid, changes in events.items():
        times, stacks, active = [], [], []
        for timestamp, push, _, label in sorted(changes):
            if push:
                active.append(label.removeprefix("halo.module."))
            else:
                assert active.pop() == label.removeprefix("halo.module.")
            times.append(timestamp)
            stacks.append(tuple(active))
        indexes[tid] = (times, stacks)
    api = {corr:(ts,tid) for corr,ts,tid in db.execute("SELECT correlationId,start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    kernels, activity = [], []
    symbols, short_names, copy_owners, owners, copy_types = (Counter() for _ in range(5))
    gate_copies = 0
    for a,b,corr,dname,sname in db.execute("SELECT start,end,correlationId,demangledName,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",(left,right)):
        a,b = max(a,left),min(b,right)
        duration = b-a
        name = strings[dname]
        scopes = ()
        if corr in api:
            ts,tid = api[corr]
            if tid in indexes:
                times,stacks = indexes[tid]
                index = bisect_right(times,ts)-1
                if index >= 0:
                    scopes = stacks[index]
        owner = scopes[-1] if scopes else "outside module forwards"
        owners[owner] += duration
        kernels.append((a,b))
        symbols[name] += duration
        short_names[strings[sname]] += duration
        if "direct_copy_kernel_cuda" in name or "bfloat16_copy_kernel_cuda" in name:
            copy_owners[owner] += duration
            copy_types[name] += duration
            if "Inkling2LoopMessageGate" in scopes:
                gate_copies += duration
    activity.extend(kernels)
    tables = {t for (t,) in db.execute("SELECT name FROM sqlite_master")}
    for table in ("CUPTI_ACTIVITY_KIND_MEMSET","CUPTI_ACTIVITY_KIND_MEMCPY"):
        if table in tables:
            activity.extend((max(a,left),min(b,right)) for a,b in db.execute(f"SELECT start,end FROM {table} WHERE start<? AND end>?",(right,left)))
    db.close()
    return dict(wall_ms=(right-left)/1e6, kernel_busy_ms=union(kernels)/1e6,
                idle_ms=(right-left-union(activity))/1e6, kernel_calls=len(kernels),
                copy_kernel_ms=sum(copy_owners.values())/1e6, inclusive_message_gate_copy_kernel_ms=gate_copies/1e6,
                copy_kernel_ms_by_innermost_forward=milliseconds(copy_owners),
                kernel_ms_by_innermost_forward=milliseconds(owners), kernel_ms_by_short_name=milliseconds(short_names),
                top_kernel_symbols_ms=milliseconds(Counter(dict(symbols.most_common(30)))),
                copy_kernel_ms_by_kernel=milliseconds(copy_types))


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
