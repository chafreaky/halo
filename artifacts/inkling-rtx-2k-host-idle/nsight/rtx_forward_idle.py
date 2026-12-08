"""Analyze pre-launch GPU idle intervals within an Nsight compute_loss range."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def merge(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def intersection_ms(intervals, other):
    total = i = j = 0
    while i < len(intervals) and j < len(other):
        a, b = intervals[i]
        c, d = other[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total / 1e6


def analyze(path, step):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    sl,sr = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (f"halo.official.step.{step}",)).fetchone()
    (left,right,tid), = db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='halo.trainer.compute_loss' AND start>=? AND end<=?",(sl,sr))
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    runtime = list(db.execute("SELECT start,end,nameId,correlationId,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME"))
    launches = {cid:a for a,b,n,cid,t in runtime}
    activities = [(a,b,c,names[n]) for a,b,c,n in db.execute("SELECT start,end,correlationId,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    kernels = [n for a,b,c,n in activities if left<=a<right]
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET"):
        activities.extend((a,b,c,table) for a,b,c in db.execute(f"SELECT start,end,correlationId FROM {table}"))
    gaps, prelaunch, following = [], [], Counter()
    last = sl
    for a,b,c,n in sorted(activities):
        if b<=sl or a>=sr:
            continue
        if a > last:
            gap = max(left,last),min(right,a)
            if gap[0]<gap[1]:
                gaps.append(gap)
                if c in launches:
                    interval = gap[0],min(gap[1],launches[c])
                    if interval[1]>interval[0]:
                        prelaunch.append(interval)
                        following[n] += (interval[1]-interval[0])/1e6
        last=max(last,b)
    if last<right:
        gaps.append((max(left,last),right))
    apis = {}
    for a,b,n,c,t in runtime:
        if t == tid and a < right and b>left:
            apis.setdefault(names[n],[]).append((max(left,a),min(right,b)))
    individual = {n:{"calls":len(v),"api_wall_ms":sum(b-a for a,b in merge(v))/1e6,
                      "prelaunch_overlap_ms":intersection_ms(prelaunch,merge(v))} for n,v in apis.items()}
    vm = {"cuMemSetAccess","cuMemMap","cuMemCreate","cuMemRelease","cuMemUnmap","cuMemAddressReserve","cuMemAddressFree"}
    ranges = list(db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE start<? AND end>? AND text IS NOT NULL",(right,left)))
    def sum_ms(v): return sum(b-a for a,b in v)/1e6
    pre_ms = sum_ms(prelaunch)
    overlap = intersection_ms(prelaunch,merge([i for v in apis.values() for i in v]))
    result = {"step":step,"step_ms":(sr-sl)/1e6,"forward_wall_ms":(right-left)/1e6,"forward_gpu_idle_ms":sum_ms(gaps),
              "forward_prelaunch_ms":pre_ms,"main_thread_cuda_api_overlap_ms":overlap,
              "prelaunch_outside_main_thread_cuda_api_ms":pre_ms-overlap,
              "virtual_memory_api_overlap_ms":intersection_ms(prelaunch,merge([i for n,v in apis.items() if n in vm for i in v])),
              "vm_calls":{n:m for n,m in individual.items() if n in vm},
              "top_api_overlap":sorted(individual.items(),key=lambda v:-v[1]["prelaunch_overlap_ms"])[:10],
              "forward_prelaunch_ms_by_next_activity":following.most_common(15),
              "retained_state_scan_overlap_ms":intersection_ms(prelaunch,merge([(a,b) for a,b,n in ranges if n.endswith(".layer_state")])),
              "forward_grouped_gemm_calls":kernels.count("_grouped_mm_kernel")}
    assert 0 <= result["virtual_memory_api_overlap_ms"] <= overlap+1e-6 <= pre_ms+2e-6
    # Use ordered GPU launch landmarks. The intervals between these landmarks also include
    # surrounding decoder work, so this breakdown deliberately avoids claiming module ownership.
    pairs = sorted((a,n) for a,b,c,n in activities if left <= a < right and n in ("_histogram_kernel","_gather_reduce_kernel"))
    assert [n for a,n in pairs] == ["_histogram_kernel","_gather_reduce_kernel"] * 48
    boundaries = [left]+[a for a,n in pairs]+[right]
    spans = [(a,b) for a,b in zip(boundaries,boundaries[1:])]
    by_segment = [intersection_ms(prelaunch,[span]) for span in spans]
    result["route_histogram_to_expert_combine_prelaunch_ms"] = sum(by_segment[1::2])
    result["between_expert_combine_and_next_route_histogram_ms"] = sum(by_segment[2:-1:2])
    result["before_first_route_histogram_ms"] = by_segment[0]
    result["after_last_expert_combine_ms"] = by_segment[-1]
    result["inter_expert_gap_ms_by_decoder_interval"] = by_segment[2:-1:2]
    assert abs(sum(by_segment)-pre_ms)<1e-6
    phase_spans = {}
    def phase(name, start, end):
        phase_spans.setdefault(name,[]).append((start,end))
    symbols = sorted((a,n) for a,b,c,n in activities if left <= a < right)
    last_combine = left
    for i in range(48):
        hist, combine = pairs[i*2][0], pairs[i*2+1][0]
        attention = [a for a,n in symbols if last_combine <= a < hist and n == "triton_tem_fused_flex_attention_0"]
        gates = [a for a,n in symbols if last_combine <= a < hist and n == "_output_gate_forward"]
        assert attention and len(gates)==1 and max(attention)<=gates[0]
        phase("forward_entry_to_first_attention" if i==0 else "previous_expert_combine_to_next_attention",last_combine,attention[0])
        phase("first_attention_to_output_gate",attention[0],gates[0])
        phase("output_gate_to_route_histogram",gates[0],hist)
        phase("route_histogram_to_expert_combine",hist,combine)
        last_combine=combine
    phase("final_expert_combine_to_forward_return",last_combine,right)
    result["forward_launch_landmark_intervals"] = {
        name: {"count":len(spans),"prelaunch_ms":intersection_ms(prelaunch,spans),"wall_ms":sum_ms(spans)}
        for name,spans in phase_spans.items()
    }
    gc_ranges=merge([(a,b) for a,b,n in ranges if n.startswith("halo.python.gc.")])
    gc_idle=[]
    for a,b in gc_ranges:
        gc_idle.extend((max(a,x),min(b,y)) for x,y in prelaunch if x<b and y>a)
    for name,spans in phase_spans.items():
        result["forward_launch_landmark_intervals"][name]["overlap_with_gc_ms"]=intersection_ms(gc_idle,spans)
    assert abs(sum(v["prelaunch_ms"] for v in result["forward_launch_landmark_intervals"].values())-pre_ms)<1e-6
    db.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database",type=Path)
    parser.add_argument("step",type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(args.database,args.step),indent=2))
