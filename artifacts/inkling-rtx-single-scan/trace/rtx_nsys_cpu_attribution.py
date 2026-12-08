"""Attribute pre-launch GPU idle gaps to overlapping CPU NVTX ranges in an Nsight SQLite export."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def _tables(db):
    return {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _columns(db, table):
    return {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}


def _strings(db, tables):
    if "StringIds" not in tables:
        return {}
    return dict(db.execute("SELECT id, value FROM StringIds"))


def _union_ns(intervals):
    total = 0
    right = None
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if right is None or start >= right:
            total += end - start
        else:
            total += max(0, end - right)
        right = max(right or end, end)
    return total


def _overlap(left, right):
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def _label(text, text_id, strings):
    if text not in (None, ""):
        return text.decode(errors="replace") if isinstance(text, bytes) else str(text)
    return strings.get(text_id, f"<NVTX text id {text_id}>")


def analyze(
    database: Path, step_range: str = "halo.official.step.6", largest: int = 30
):
    uri = database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        tables = _tables(db)
        required = {
            "NVTX_EVENTS",
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "CUPTI_ACTIVITY_KIND_KERNEL",
        }
        missing = sorted(required - tables)
        if missing:
            raise ValueError(
                f"Nsight SQLite database is missing required tables: {', '.join(missing)}"
            )

        strings = _strings(db, tables)
        nvtx_columns = _columns(db, "NVTX_EVENTS")
        if not {"start", "end", "textId"}.issubset(nvtx_columns):
            raise ValueError(f"Unexpected NVTX_EVENTS schema: {sorted(nvtx_columns)}")
        text_expr = "text" if "text" in nvtx_columns else "NULL"
        nvtx_rows = db.execute(
            f"SELECT start, end, {text_expr}, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"
        ).fetchall()
        decoded_ranges = [
            (int(start), int(end), _label(text, text_id, strings))
            for start, end, text, text_id in nvtx_rows
            if start is not None and end is not None
        ]
        step_ranges = [
            (start, end) for start, end, name in decoded_ranges if name == step_range
        ]
        if len(step_ranges) != 1:
            raise ValueError(
                f"Expected one NVTX range named {step_range!r}, found {len(step_ranges)}"
            )
        step_start, step_end = step_ranges[0]
        if step_end <= step_start:
            raise ValueError(f"Invalid step interval: {step_start=} {step_end=}")

        runtime_columns = _columns(db, "CUPTI_ACTIVITY_KIND_RUNTIME")
        runtime_required = {"start", "end", "correlationId", "nameId"}
        if not runtime_required.issubset(runtime_columns):
            raise ValueError(
                f"Unexpected CUDA runtime schema: {sorted(runtime_columns)}"
            )
        runtime = {}
        for start, end, correlation, name_id in db.execute(
            "SELECT start, end, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        ):
            runtime[int(correlation)] = (
                int(start),
                int(end),
                strings.get(name_id, str(name_id)),
            )

        activities = []
        kernel_columns = _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        kernel_required = {"start", "end", "correlationId", "shortName"}
        if not kernel_required.issubset(kernel_columns):
            raise ValueError(f"Unexpected CUDA kernel schema: {sorted(kernel_columns)}")
        for start, end, correlation, short_name in db.execute(
            "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < ? AND end > ?",
            (step_end, step_start),
        ):
            activities.append(
                (
                    max(int(start), step_start),
                    min(int(end), step_end),
                    int(correlation),
                    strings.get(short_name, str(short_name)),
                )
            )

        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table not in tables:
                continue
            columns = _columns(db, table)
            if not {"start", "end", "correlationId"}.issubset(columns):
                continue
            for start, end, correlation in db.execute(
                f"SELECT start, end, correlationId FROM {table} WHERE start < ? AND end > ?",
                (step_end, step_start),
            ):
                activities.append(
                    (
                        max(int(start), step_start),
                        min(int(end), step_end),
                        int(correlation),
                        table,
                    )
                )

        if not activities:
            raise ValueError(f"No CUDA activity overlaps NVTX step {step_range!r}")
        cpu_ranges = [
            (start, end, name)
            for start, end, name in decoded_ranges
            if name != step_range and start < step_end and end > step_start
        ]

        idle_gaps = []
        last = step_start
        for start, end, correlation, symbol in sorted(activities):
            if start > last:
                gap_start, gap_end = last, start
                api = runtime.get(correlation)
                if api is None:
                    prelaunch_end = gap_start
                    api_name = None
                else:
                    prelaunch_end = min(gap_end, max(gap_start, api[0]))
                    api_name = api[2]
                prelaunch = (gap_start, prelaunch_end)
                per_range = defaultdict(int)
                overlap_intervals = []
                for cpu_start, cpu_end, name in cpu_ranges:
                    overlap_ns = _overlap(prelaunch, (cpu_start, cpu_end))
                    if overlap_ns:
                        per_range[name] += overlap_ns
                        overlap_intervals.append(
                            (max(prelaunch[0], cpu_start), min(prelaunch[1], cpu_end))
                        )
                idle_gaps.append(
                    {
                        "start_ns": gap_start,
                        "end_ns": gap_end,
                        "prelaunch_end_ns": prelaunch_end,
                        "idle_ms": (gap_end - gap_start) / 1e6,
                        "prelaunch_ms": (prelaunch_end - gap_start) / 1e6,
                        "api_to_activity_ms": (gap_end - prelaunch_end) / 1e6,
                        "api_matched": api is not None,
                        "runtime_api": api_name,
                        "next_activity": symbol,
                        "cpu_range_union_overlap_ms": _union_ns(overlap_intervals)
                        / 1e6,
                        "cpu_range_overlap_ms": {
                            name: value / 1e6 for name, value in per_range.items()
                        },
                    }
                )
            last = max(last, end)

        prelaunch_by_name = defaultdict(int)
        prelaunch_union = []
        for gap in idle_gaps:
            start, end = gap["start_ns"], gap["prelaunch_end_ns"]
            if end <= start:
                continue
            for cpu_start, cpu_end, name in cpu_ranges:
                value = _overlap((start, end), (cpu_start, cpu_end))
                if value:
                    prelaunch_by_name[name] += value
                    prelaunch_union.append((max(start, cpu_start), min(end, cpu_end)))

        largest_gaps = sorted(idle_gaps, key=lambda gap: gap["idle_ms"], reverse=True)[
            :largest
        ]
        total_idle_ns = sum(gap["end_ns"] - gap["start_ns"] for gap in idle_gaps)
        total_prelaunch_ns = sum(
            gap["prelaunch_end_ns"] - gap["start_ns"] for gap in idle_gaps
        )
        return {
            "database": str(database.resolve()),
            "step_range": step_range,
            "step_wall_ms": (step_end - step_start) / 1e6,
            "cuda_activity_count": len(activities),
            "cpu_nvtx_range_count": len(cpu_ranges),
            "gpu_idle_gap_count": len(idle_gaps),
            "gpu_idle_total_ms": total_idle_ns / 1e6,
            "gpu_prelaunch_idle_total_ms": total_prelaunch_ns / 1e6,
            "gpu_api_to_activity_total_ms": (total_idle_ns - total_prelaunch_ns) / 1e6,
            "unmatched_gap_count": sum(not gap["api_matched"] for gap in idle_gaps),
            "cpu_range_union_overlap_with_prelaunch_ms": _union_ns(prelaunch_union)
            / 1e6,
            "cpu_range_overlap_with_prelaunch_ms_by_name": {
                name: value / 1e6
                for name, value in sorted(
                    prelaunch_by_name.items(), key=lambda item: -item[1]
                )
            },
            "largest_gaps": largest_gaps,
            "tail_after_last_cuda_activity_ms": (step_end - last) / 1e6,
            "method": (
                "CPU NVTX ranges are intersected with idle gaps before the correlated CUDA runtime launch begins. "
                "Nested CPU ranges overlap and their per-name totals are not additive. GPU activity is the union of kernels, copies, and memsets."
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "database",
        type=Path,
        help="Nsight Systems SQLite export, usually made with nsys export --type sqlite",
    )
    parser.add_argument("--step-range", default="halo.official.step.6")
    parser.add_argument("--largest", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.largest < 0:
        parser.error("--largest must be non-negative")
    result = analyze(args.database, args.step_range, args.largest)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
