"""Match launch neighborhoods from a labeled Kineto trace to a retained-path Nsight step."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sqlite3


def kineto_context(trace, short_names, radii):
    events = [
        e for e in json.load(gzip.open(trace))["traceEvents"] if e.get("ph") == "X"
    ]
    by_thread = defaultdict(list)
    labels = {}
    for e in events:
        if e["name"].startswith("InklingModule/") or e.get("cat") in (
            "cuda_runtime",
            "cuda_driver",
        ):
            by_thread[e["pid"], e["tid"]].append(e)
    for thread in by_thread.values():
        active = []
        for e in sorted(thread, key=lambda e: (e["ts"], -e["dur"])):
            t = e["ts"]
            active = [s for s in active if s[0] > t]
            if e["name"].startswith("InklingModule/"):
                active.append((t + e["dur"], e["name"].split("/", 1)[1]))
            elif "correlation" in e["args"] and active:
                labels[e["args"]["correlation"]] = min(active)[1]
    cache = {}
    signature = []
    owners = []
    for e in sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    ):
        name = e["name"]
        if name not in cache:
            # Match the outer function before any template parameters.
            tokens = name.split("<", 1)[0].split("(", 1)[0].split("::")[-1].split()
            symbol = tokens[-1] if tokens else name
            cache[name] = symbol if symbol in short_names else name
        signature.append((cache[name], *e["args"]["grid"], *e["args"]["block"]))
        owners.append(labels.get(e["args"].get("correlation"), "unlabeled"))
    lookup = {r: defaultdict(set) for r in radii}
    for r in radii:
        for i in range(r, len(signature) - r):
            lookup[r][tuple(signature[i - r : i + r + 1])].add(owners[i])
    return lookup


def main(db_path, trace, step):
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    left, right = db.execute(
        "select start,end from NVTX_EVENTS where text='halo.trainer.compute_loss'"
    ).fetchone()
    assert (
        db.execute(
            "select count(*) from NVTX_EVENTS where text=?",
            (f"halo.official.step.{step}",),
        ).fetchone()[0]
        == 1
    )
    rows = db.execute(
        "select k.start,k.end,correlationId,s.value,gridX,gridY,gridZ,blockX,blockY,blockZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start"
    ).fetchall()
    keys = [tuple(r[3:]) for r in rows]
    radii = [3, 1]
    lookup = kineto_context(trace, {k[0] for k in keys}, radii)
    by_id = {}
    for i, row in enumerate(rows):
        for r in radii:
            candidates = lookup[r].get(tuple(keys[i - r : i + r + 1]), set())
            if len(candidates) == 1:
                by_id[row[2]] = next(iter(candidates))
                break
    activities = [(a, b, c) for a, b, c, *_ in rows]
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        activities.extend(db.execute(f"select start,end,correlationId from {table}"))
    combines = [
        a
        for a, b, c, name, *_ in rows
        if left <= a < right and name == "_gather_reduce_kernel"
    ]
    attention = [
        a
        for a, b, c, name, *_ in rows
        if left <= a < right and name == "triton_tem_fused_flex_attention_0"
    ]
    spans = [(a, attention[bisect_left(attention, a)]) for a in combines[:-1]]
    assert len(spans) == 47
    gc = sorted(
        db.execute(
            "select start,end from NVTX_EVENTS where text like 'halo.python.gc.%' and end is not null"
        )
    )
    launch = dict(
        db.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME")
    )
    ms = Counter()
    hits = Counter()
    last = left
    for a, b, c in sorted(activities):
        if b <= left or a >= right:
            continue
        if last < a and c in launch:
            end = min(a, launch[c])
            pos = bisect_left(spans, (end + 1,)) - 1
            if pos >= 0:
                l = max(last, spans[pos][0])
                h = min(end, spans[pos][1])
                if h > l:
                    ns = h - l - sum(max(0, min(h, y) - max(l, x)) for x, y in gc)
                    owner = by_id.get(c, "unmatched")
                    ms[owner] += ns / 1e6
                    hits[owner] += 1
        last = max(last, b)
    total = sum(ms.values())
    return dict(
        step=step,
        intervals=len(spans),
        total_ms=total,
        ms_by_next_module=dict(ms.most_common()),
        gaps_by_next_module=dict(hits.most_common()),
        labeled_fraction=1 - (ms["unmatched"] + ms["unlabeled"]) / total,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("kineto", type=Path)
    p.add_argument("step", type=int)
    a = p.parse_args()
    print(json.dumps(main(a.database, a.kineto, a.step), indent=2))
