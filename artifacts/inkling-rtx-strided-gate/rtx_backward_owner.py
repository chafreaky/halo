"""Attribute backwards kernels to the forward module PyTorch recorded for their autograd node."""
import collections
import gzip
import json
import sys

with gzip.open(sys.argv[1]) as stream:
    events = [e for e in json.load(stream)["traceEvents"] if e.get("ph") == "X" or e.get("cat") == "fwdbwd"]
steps = [(e["ts"], e["ts"]+e["dur"]) for e in events if e.get("cat")=="user_annotation" and e["name"].startswith("ProfilerStep#")]
flow_ends = {(e["pid"], e["tid"], e["ts"]): e["id"] for e in events if e.get("cat")=="fwdbwd" and e["ph"]=="f"}
host = collections.defaultdict(list)
for e in events:
    if e.get("cat") in ("cpu_op","user_annotation","cuda_runtime","cuda_driver","fwdbwd"):
        host[e["pid"],e["tid"]].append(e)
forward = collections.defaultdict(set)
launches = {}
for (pid,tid), thread in host.items():
    stack = []
    for e in sorted(thread, key=lambda e:(e["ts"], -e.get("dur",0))):
        while stack and stack[-1][0] <= e["ts"]:
            stack.pop()
        module, backward = stack[-1][1:] if stack else (None, None)
        if e.get("cat") == "fwdbwd":
            if e["ph"] == "s" and module:
                forward[pid,e["id"]].add(module)
            continue
        name = e["name"]
        args = e.get("args", {})
        seq = args.get("Sequence number", -1)
        if name.startswith(("InklingModule/", "ep.expert_compute")) or name == "_LigerChunkedFrozenHeadCE":
            module = name
        if "Backward" in name and seq >= 0:
            flow = flow_ends.get((pid,tid,e["ts"]))
            if flow is None and backward and backward[0] == seq:
                flow = backward[1]
            backward = (seq, flow, name.split(": ")[-1])
        if e.get("cat") in ("cuda_runtime","cuda_driver"):
            correlation = args.get("correlation")
            if correlation is not None:
                launches[correlation] = (pid, module, backward)
        else:
            stack.append((e["ts"]+e["dur"],module,backward))
by_module = collections.Counter()
by_node = collections.Counter()
coverage = collections.Counter()
for e in events:
    if e.get("cat") != "kernel":
        continue
    dur = sum(max(0,min(b,e["ts"]+e["dur"])-max(a,e["ts"])) for a,b in steps)/1000
    if not dur:
        continue
    pid, mod, node = launches.get(e.get("args",{}).get("correlation"),(None,None,None))
    if mod:
        coverage["inside_forward_ranges"] += dur
    elif node:
        choices = forward[pid,node[1]]
        if len(choices)==1:
            by_module[next(iter(choices))] += dur
            coverage["joined_unique_forward_module"] += dur
        else:
            coverage["ambiguous" if choices else "forward_unlabelled"] += dur
        by_node[node[2]] += dur
    else:
        coverage["outside_without_backward_sequence"] += dur
print(json.dumps({"coverage_ms":coverage,"backward_gpu_ms_by_unique_forward_module":by_module.most_common(),"outside_gpu_ms_by_backward_node":by_node.most_common(35)},indent=2))
