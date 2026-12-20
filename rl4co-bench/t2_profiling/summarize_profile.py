"""Summarize greedy AM/TSP batch timings and Kineto traces in separate CSV columns."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

HOST_CLASSES = ("sync", "launch", "torch_runtime", "python", "unattributed")
CUDA_DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
GPU_MATH_HINTS = ("gemm", "gemv", "matmul", "bmm", "fmha", "attention")
RUNTIME_CATEGORIES = {"cuda_runtime", "cuda_driver"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def start(event: dict) -> float:
    return float(event["ts"])


def end(event: dict) -> float:
    return start(event) + float(event["dur"])


def union_duration(intervals: Iterable[tuple[float, float]]) -> float:
    total = 0.0
    last_stop = -math.inf
    for lo, hi in sorted(intervals):
        if hi > last_stop:
            total += max(0, hi - max(lo, last_stop))
            last_stop = hi
    return total


def host_class(event: dict) -> str | None:
    category = event.get("cat", "")
    name = event["name"].lower()
    if category in RUNTIME_CATEGORIES:
        if "synchronize" in name and "streamwait" not in name:
            return "sync"
        if "launchkernel" in name or "graphlaunch" in name or "launchcooperativekernel" in name:
            return "launch"
        return "torch_runtime"
    if category == "cpu_op":
        return "torch_runtime"
    # Count project frames only. Profiler wrapper frames can span the whole trace.
    if category == "python_function" and any(
        token in name for token in ("rl4co/", "rl4co\\", "run_profile.py")
    ):
        return "python"
    return None


def exclusive_host_time(activity: list[tuple[float, float, str]], lo: float, hi: float) -> Counter:
    """Attribute each instant on the inference thread to its highest priority event."""
    endpoints = [(lo, "unattributed", 1), (hi, "unattributed", -1)]
    for a, b, name in activity:
        left, right = max(lo, a), min(hi, b)
        if right > left:
            endpoints.extend(((left, name, 1), (right, name, -1)))
    active = Counter()
    totals = Counter()
    last = lo
    for t, label, delta in sorted(endpoints):
        if t > last:
            owner = next(key for key in HOST_CLASSES if active[key] > 0)
            totals[owner] += t - last
        active[label] += delta
        last = t
    return totals


def trace_metrics(path: Path, *, require_cuda: bool) -> dict:
    events = [
        event
        for event in read_json(path)["traceEvents"]
        if event.get("ph") == "X" and float(event.get("dur", 0)) > 0
    ]
    scopes = sorted((e for e in events if e["name"] == "benchmark.inference"), key=start)
    boundaries = [e for e in events if e["name"] == "benchmark.boundary_sync"]
    if not scopes:
        raise ValueError(f"No benchmark.inference ranges in {path}")
    # The host partition ends at inference exit. CUDA work may continue until
    # the boundary sync, so the two percentages use different time windows.
    host = Counter()
    counts = Counter()
    kernel_us = math_us = device_us = gpu_window_us = boundary_us = 0.0
    host_events = [(e, kind) for e in events if (kind := host_class(e)) is not None]
    gpu_events = [e for e in events if e.get("cat") in CUDA_DEVICE_CATEGORIES]
    if require_cuda and not any(event.get("cat") == "kernel" for event in gpu_events):
        raise ValueError(f"No CUDA kernel events in {path}; check Kineto/CUPTI capture")

    for i, scope in enumerate(scopes):
        lo, hi = start(scope), end(scope)
        identity = scope.get("pid"), scope.get("tid")
        next_lo = start(scopes[i + 1]) if i + 1 < len(scopes) else math.inf
        if next_lo < hi:
            raise ValueError(f"Overlapping benchmark.inference ranges in {path}")
        tail = next(
            (
                e
                for e in sorted(boundaries, key=start)
                if (e.get("pid"), e.get("tid")) == identity and hi <= start(e) < next_lo
            ),
            None,
        )
        if tail is None and require_cuda:
            raise ValueError(f"Missing benchmark.boundary_sync after an inference range in {path}")
        device_hi = end(tail) if tail is not None else hi
        if device_hi > next_lo:
            raise ValueError(f"CUDA boundary overlaps the next inference range in {path}")
        if tail is not None:
            boundary_us += float(tail["dur"])
        activity = []
        for event, kind in host_events:
            if (
                (event.get("pid"), event.get("tid")) == identity
                and start(event) < hi
                and end(event) > lo
            ):
                activity.append((start(event), end(event), kind))
                counts[kind] += lo <= start(event) < hi
        host.update(exclusive_host_time(activity, lo, hi))
        if gpu_events:
            intervals = []
            kernels = []
            arithmetic = []
            for event in gpu_events:
                a, b = max(lo, start(event)), min(device_hi, end(event))
                if b <= a:
                    continue
                intervals.append((a, b))
                if event.get("cat") == "kernel":
                    kernels.append((a, b))
                    if any(marker in event["name"].lower() for marker in GPU_MATH_HINTS):
                        arithmetic.append((a, b))
            if require_cuda and not kernels:
                raise ValueError(f"Missing kernel activity in inference range {i} in {path}")
            # Count overlapping streams once. Names only hint at the work done
            # inside a kernel, so these durations cannot measure arithmetic utilisation.
            device_us += union_duration(intervals)
            kernel_us += union_duration(kernels)
            math_us += union_duration(arithmetic)
            gpu_window_us += device_hi - lo

    host_us = sum(host.values())
    return {
        "trace_batches": len(scopes),
        "trace_host_ms_per_batch": host_us / len(scopes) / 1000,
        **{f"host_{key}_pct": 100 * host[key] / host_us for key in HOST_CLASSES},
        "sync_calls_per_batch": counts["sync"] / len(scopes),
        "launch_calls_per_batch": counts["launch"] / len(scopes),
        "boundary_sync_ms_per_batch": boundary_us / len(scopes) / 1000,
        "device_busy_pct": 100 * device_us / gpu_window_us if gpu_window_us else None,
        "device_kernel_pct": 100 * kernel_us / gpu_window_us if gpu_window_us else None,
        "device_math_hint_pct": 100 * math_us / gpu_window_us if gpu_window_us else None,
    }


def percentile95(values: list[float]) -> float:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def is_greedy(row: dict) -> bool:
    """Check both fields because a single forced start also has k=1 in older data."""
    # CSV readers yield strings, while JSON metadata uses integers.
    return str(row.get("k")) == "1" and row.get("decode_type") == "greedy"


def case_metrics(folder: Path, metadata: dict, *, measurement: bool) -> dict:
    if not is_greedy(metadata) or folder.name != f"n{metadata['n']}-b{metadata['b']}-k1":
        raise ValueError(f"Expected an ordinary greedy TSP case in {folder}")
    if metadata.get("measurement") is not measurement:
        raise ValueError(f"Run and case measurement classification disagree in {folder}")
    fields = ("n", "b", "k", "decode_type", "status")
    result = {"case": folder.name, **{key: metadata[key] for key in fields}}
    if metadata["status"] != "ok":
        if metadata["status"] not in ("oom", "failed"):
            raise ValueError(f"Case in {folder} has not finished")
        return result
    timings = read_rows(folder / "timings.jsonl")
    routes = read_rows(folder / "routes.jsonl")
    # Validation and profiler replays run outside the timed window. Match
    # each timed batch to its original instances before reporting tour costs.
    if len(timings) != metadata["num_timed_batches"] or any(
        row["batch_index"] != i or row["batch_size"] != metadata["b"] for i, row in enumerate(timings)
    ):
        raise ValueError(f"Batch count, order or size disagrees with case metadata in {folder}")
    latencies = [row["latency_ms"] for row in timings]
    total_instances = sum(row["batch_size"] for row in timings)
    if not latencies or any(not math.isfinite(x) or x <= 0 for x in latencies):
        raise ValueError(f"Missing or invalid timings in {folder}")
    if len(routes) != total_instances or not routes:
        raise ValueError(f"Expected one solution record per timed instance in {folder}")
    for index, route in enumerate(routes):
        batch, offset = divmod(index, metadata["b"])
        instance = timings[batch]["first_instance_index"] + offset
        if route["batch_index"] != batch or route["instance_index"] != instance:
            raise ValueError(f"Route does not match batch {batch}, instance {instance} in {folder}")
    if any(not math.isfinite(row["cost"]) or row["cost"] < 0 for row in routes):
        raise ValueError(f"Invalid tour costs in {folder}")
    trace = (
        trace_metrics(folder / "trace.json", require_cuda=measurement)
        if metadata["profile_batches"]
        else {"trace_batches": 0}
    )
    if trace["trace_batches"] != metadata["profile_batches"]:
        raise ValueError(f"Profiled batch count disagrees with case metadata in {folder}")
    return {
        **result,
        "timed_batches": len(timings),
        "timed_instances": total_instances,
        "p50_ms": statistics.median(latencies),
        "p95_ms": percentile95(latencies),
        "instances_per_second": 1000 * total_instances / sum(latencies),
        "mean_tour_length": statistics.fmean(row["cost"] for row in routes),
        "peak_cuda_memory_bytes": metadata.get("peak_cuda_memory_bytes"),
        **trace,
    }


def migration_rows(rows: list[dict]) -> list[dict]:
    """Compare the endpoints of each sweep while holding the other axis fixed."""
    migrations = []
    for axis, fixed in (("n", "b"), ("b", "n")):
        groups = {}
        for row in rows:
            if row["status"] == "ok" and is_greedy(row):
                groups.setdefault(row[fixed], []).append(row)
        for group in groups.values():
            smaller, larger = min(group, key=lambda x: x[axis]), max(group, key=lambda x: x[axis])
            if smaller[axis] == larger[axis]:
                continue
            metrics = (
                "host_sync_pct",
                "host_launch_pct",
                "host_torch_runtime_pct",
                "host_python_pct",
                "host_unattributed_pct",
                "device_busy_pct",
                "device_math_hint_pct",
            )
            deltas = {
                f"delta_{key}_points": larger[key] - smaller[key]
                if smaller.get(key) is not None and larger.get(key) is not None
                else None
                for key in metrics
            }
            migrations.append(
                {
                    "axis": axis,
                    "first": smaller["case"],
                    "last": larger["case"],
                    "decode_type": smaller["decode_type"],
                    **deltas,
                    "latency_p50_ratio": larger["p50_ms"] / smaller["p50_ms"],
                }
            )
    return migrations


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(run_dir: Path, output: Path) -> None:
    run = read_json(run_dir / "run.json")
    if run.get("schema") != "rl4co-bench/profile-run@1" or run.get("status") not in ("ok", "failed"):
        raise ValueError("Expected a completed RL4CO profiling run")
    rows = []
    for case in run["cases"]:
        if not isinstance(case, str) or Path(case).name != case or case in (".", ".."):
            raise ValueError("Invalid case directory in run.json")
        folder = run_dir / case
        meta = read_json(folder / "case.json")
        if meta.get("schema") != "rl4co-bench/profile-case@1":
            raise ValueError(f"Unsupported case schema in {folder}")
        rows.append(case_metrics(folder, meta, measurement=run["measurement"]))
    if not rows:
        raise ValueError("No cases to summarize")
    migrations = migration_rows(rows)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "cases.csv", rows)
    if migrations:
        write_csv(output / "migration.csv", migrations)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory that contains run.json")
    parser.add_argument("--output", required=True, type=Path, help="New directory for CSV summaries")
    args = parser.parse_args()
    try:
        summarize(args.run, args.output)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(args.output / "cases.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
