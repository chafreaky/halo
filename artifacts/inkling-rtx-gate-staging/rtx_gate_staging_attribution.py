"""Label forward and checkpoint-replay gate kernels by their position in the three pinned projection calls."""

import collections
import gzip
import json
import sys

with gzip.open(sys.argv[1]) as f:
    es = [e for e in json.load(f)["traceEvents"] if e.get("ph") == "X"]
steps = [
    (e["ts"], e["ts"] + e["dur"])
    for e in es
    if e["name"].startswith("ProfilerStep#") and e.get("cat") == "user_annotation"
]
kernels = collections.defaultdict(list)
for e in es:
    if e.get("cat") == "kernel":
        t = (
            sum(
                max(0, min(end, e["ts"] + e["dur"]) - max(start, e["ts"]))
                for start, end in steps
            )
            / 1000
        )
        if t and "External id" in e["args"]:
            kernels[e["args"]["External id"]].append((t, e["name"]))
state = {}
stats = collections.defaultdict(lambda: [0, 0.0, set()])
for e in sorted(
    (e for e in es if e.get("cat") in ("cpu_op", "user_annotation")),
    key=lambda e: (e["ts"], -e["dur"]),
):
    key = e["pid"], e["tid"]
    n = e["name"]
    if n.endswith("/Inkling2LoopMessageGate"):
        state[key] = [e["ts"] + e["dur"], 0, False]
        continue
    if key not in state or e["ts"] >= state[key][0]:
        continue
    s = state[key]
    if n == "aten::linear":
        s[1] += 1
        s[2] = False
    if n not in ("aten::copy_", "aten::cat", "aten::mm"):
        continue
    ks = kernels.get(e.get("args", {}).get("External id"))
    if not ks:
        continue
    if n == "aten::copy_":
        name = (
            (
                "normalized pair cast"
                if "bfloat16_copy_kernel_cuda" in ks[0][1]
                else "rms_norm contiguous"
            )
            if s[1] == 0
            else ("down output cast" if not s[2] else "forget input cast")
            if s[1] == 1
            else ("gain input cast" if "bfloat16_copy_kernel_cuda" in ks[0][1] else "forget output cast")
            if s[1] == 2
            else "gain output cast"
        )
        s[2] = True
    else:
        name = f"{n} #{s[1]}"
    for t, k in ks:
        v = stats[name]
        v[0] += 1
        v[1] += t
        v[2].add(k)
for n, (c, t, k) in stats.items():
    print(n, c, round(t, 4), sorted(k)[0][:160])
