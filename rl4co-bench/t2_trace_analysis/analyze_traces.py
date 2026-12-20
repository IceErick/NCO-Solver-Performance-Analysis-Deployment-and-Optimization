"""Reanalyse seven archived greedy AM/TSP CUDA traces without loading the model or rerunning inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t2_profiling"))
import itertools

from summarize_profile import (
    CUDA_DEVICE_CATEGORIES,
    HOST_CLASSES,
    RUNTIME_CATEGORIES,
    case_metrics,
    end,
    host_class,
    read_json,
    start,
    union_duration,
)

ANCHOR = "n100-b16-k1"
# Sample the shared anchor in each campaign, plus the endpoints of the
# batch-size sweep and two larger instance sizes. Each trace covers one replay.
CAMPAIGNS = {
    "initial": ("initial/profile", [ANCHOR]),
    "size": ("size/block-1/profile", [ANCHOR, "n200-b16-k1", "n1000-b16-k1"]),
    "batch": ("batch/block-1/profile", [ANCHOR, "n100-b1-k1", "n100-b64-k1"]),
}
# Function definition lines in the pinned library. These are not instruction line numbers.
ENCODER = "rl4co/models/zoo/am/encoder.py(68): forward"
PRE = "rl4co/models/zoo/am/decoder.py(195): pre_decoder_hook"
POST = "rl4co/utils/decoding.py(332): post_decoder_hook"
STEPS = {
    "rl4co/models/zoo/am/decoder.py(156): forward": "decoder_forward",
    "rl4co/utils/decoding.py(344): step": "select_action",
    "rl4co/envs/common/base.py(121): step": "environment_step",
}
STAGES = {
    ENCODER: "encoder",
    **STEPS,
    "benchmark.policy": "policy_other",
    "benchmark.h2d": "h2d",
    "benchmark.reset": "reset",
    "benchmark.d2h": "d2h",
    "benchmark.inference": "harness",
    "decode_loop": "loop_other",
}
# Operation-associated kernel time. Arithmetic instructions within a kernel are not isolated.
GROUPS = {
    "matrix_attention": {
        "mm",
        "bmm",
        "addmm",
        "_efficient_attention_forward",
        "_flash_attention_forward",
        "_scaled_dot_product_flash_attention",
    },
    "other_numeric": {
        "add",
        "sub",
        "mul",
        "neg",
        "div",
        "remainder",
        "tanh",
        "sum",
        "mean",
        "_log_softmax",
        "native_batch_norm",
        "clamp_min",
        "linalg_vector_norm",
    },
    "selection_logic": {"max", "argmax", "any", "all", "eq", "ne", "gt", "bitwise_not", "where"},
    "index_data": {"arange", "fill_", "copy_", "cat", "roll", "gather", "scatter", "masked_fill_"},
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(events, name):
    found = [e for e in events if e["name"] == name]
    if len(found) != 1:
        raise ValueError(f"Expected one {name}, got {len(found)}")
    return found[0]


def host_ranges(events, scope, steps):
    """Validate the stack pattern before assigning the intervals between loop hooks."""
    lo, hi = start(scope), end(scope)
    host = [
        e
        for e in events
        if (e["pid"], e["tid"]) == (scope["pid"], scope["tid"])
        and start(e) < hi
        and end(e) > lo
        and e["cat"] not in CUDA_DEVICE_CATEGORIES
    ]
    frames = [e for e in host if e["cat"] == "python_function"]
    policy = unique(host, "benchmark.policy")
    encoder = unique(frames, ENCODER)
    a, b = end(unique(frames, PRE)), start(unique(frames, POST))
    if not start(policy) <= start(encoder) < end(encoder) <= a < b <= end(policy):
        raise ValueError("Encoder and decoder boundaries are out of order")
    # Every city should produce one score, action selection and state update.
    inner = sorted(
        (e for e in frames if e["name"] in STEPS and a <= start(e) and end(e) <= b), key=start
    )
    if [e["name"] for e in inner] != list(STEPS) * steps or any(
        end(x) > start(y) for x, y in itertools.pairwise(inner)
    ):
        raise ValueError(f"Expected {steps} ordered, disjoint decoder/action/environment triples")
    for e in inner:
        e["loop_step"] = True
    host.append({"cat": "derived", "name": "decode_loop", "ts": a, "dur": b - a})
    return host


def sweep(host, gpu, lo, hi):
    """Integrate disjoint slices, attributing nested scopes to the last-entered active frame."""
    points = []
    for i, e in enumerate(host + gpu):
        left, right = max(lo, start(e)), min(hi, end(e))
        if left >= right:
            continue
        cat, name = e["cat"], e["name"]
        if cat in CUDA_DEVICE_CATEGORIES:
            labels = ["device"]
        else:
            kind = host_class(e)
            labels = [kind] if kind else []
            if cat == "python_function":
                labels.append("frame")
                if name.startswith("rl4co/"):
                    labels.append("rl4co")
            if name in STAGES and (name not in STEPS or e.get("loop_step")):
                labels.append("stage")
        if labels:
            # Close before open at equal times. Longer scopes enter first on equal starts.
            points.append((left, 1, -end(e), i, labels, e))
            points.append((right, 0, 0, i, labels, e))
    active = defaultdict(dict)
    phase, gap, detail, sync = (defaultdict(Counter) for _ in range(4))
    launches = {}

    def last(key):
        return next(reversed(active[key].values()))["name"] if active[key] else "unrecorded"

    previous = lo
    for t, entering, _, i, labels, e in sorted(points):
        if t > previous:
            stage = STAGES[last("stage")]
            kind = next((k for k in HOST_CLASSES if active[k]), "unattributed")
            dt = t - previous
            phase[stage][kind] += dt
            if not active["device"]:
                gap[stage][kind] += dt
            if kind == "torch_runtime":
                detail[kind][last(kind)] += dt
            elif kind == "python":
                leaf = last("frame")
                # Group wrappers and native built-ins rather than exposing process addresses.
                if leaf.startswith("<"):
                    label = "builtin"
                elif leaf.startswith("nn.Module:"):
                    label = "module_wrapper"
                else:
                    label = leaf.split("/")[0].split("(")[0]
                detail[kind][label] += dt
            previous = t
        for key in labels:
            if entering:
                active[key][i] = e
            else:
                del active[key][i]
        if entering and e["cat"] in RUNTIME_CATEGORIES:
            if "sync" in labels:
                for label in ("torch_runtime", "rl4co", "stage"):
                    if active[label] and end(next(reversed(active[label].values()))) < end(e):
                        raise ValueError("Sync extends outside its assigned context")
                key = (STAGES[last("stage")], last("torch_runtime"), last("rl4co"), e["name"])
                sync[key]["count"] += 1
                sync[key]["us"] += e["dur"]
            if "launch" in labels:
                args = e["args"]
                corr = args["correlation"]
                if corr in launches:
                    raise ValueError("Ambiguous CUDA launch correlation")
                launches[corr] = (STAGES[last("stage")], args["External id"])
    return phase, gap, detail, sync, launches


def kernel_origins(host, gpu, launches):
    """Link kernel to launch by correlation ID and to PyTorch op by external ID."""
    ops = {e["args"]["External id"]: e["name"] for e in host if e["cat"] == "cpu_op"}
    times = defaultdict(list)
    for e in gpu:
        if e["cat"] != "kernel":
            continue
        args = e["args"]
        phase, external = launches.pop(args["correlation"])
        if external != args["External id"]:
            raise ValueError("Kernel and launch external IDs disagree")
        op = ops[external]
        group = next((k for k, names in GROUPS.items() if op.removeprefix("aten::") in names), "other")
        times[phase, group, op].append((start(e), end(e)))
    if launches or not times:
        raise ValueError("Incomplete launch/kernel matching")
    return times


def submission_gaps(host, gpu):
    """Split internal single-stream gaps at the next operation's correlated host API.

    This tests the ordering of captured events, not device idleness or causality.
    Exclude both edges of the device window, which lack adjacent observations.
    """
    if len({(e["args"]["device"], e["args"]["stream"]) for e in gpu}) != 1:
        raise ValueError("Gap analysis requires one recorded CUDA stream")
    runtime = {e["args"]["correlation"]: e for e in host if e["cat"] == "cuda_runtime"}
    ordered = sorted(gpu, key=start)
    previous_api = -math.inf
    gap = before = during = after = 0.0
    for i, event in enumerate(ordered):
        api = runtime.pop(event["args"]["correlation"])
        if event["args"]["External id"] != api["args"]["External id"]:
            raise ValueError("Device activity and host API external IDs disagree")
        if not previous_api <= start(api) <= start(event):
            raise ValueError("Inconsistent host submission order")
        previous_api = start(api)
        if i:
            a, b = end(ordered[i - 1]), start(event)
            if b < a:
                raise ValueError("Device records overlap on a single stream")
            gap += b - a
            before += max(0, start(api) - a)
            during += max(0, min(b, end(api)) - max(a, start(api)))
            after += max(0, b - max(a, end(api)))
    check_equal(before + during + after, gap, "gap partition")
    return {
        "internal_gaps": len(ordered) - 1,
        "internal_gap_ms": gap / 1000,
        "before_next_api_ms": before / 1000,
        "during_next_api_ms": during / 1000,
        "after_next_api_ms": after / 1000,
    }


def check_equal(actual, expected, message):
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-5):
        raise ValueError(f"{message}: {actual} vs {expected}")


def analyse(folder, case, old):
    events = [
        e
        for e in read_json(folder / "trace.json")["traceEvents"]
        if e.get("ph") == "X" and e.get("dur", 0) > 0
    ]
    scope = unique(events, "benchmark.inference")
    tail = unique(events, "benchmark.boundary_sync")
    lo, hi = start(scope), end(scope)
    if start(tail) < hi or (tail["pid"], tail["tid"]) != (scope["pid"], scope["tid"]):
        raise ValueError("Invalid inference boundary")
    steps = case["n"]  # Ordinary greedy selects the first city inside the loop.
    host = host_ranges(events, scope, steps)
    gpu = [
        e for e in events if e["cat"] in CUDA_DEVICE_CATEGORIES and lo < end(e) and start(e) < end(tail)
    ]
    if any(start(e) < lo or end(e) > end(tail) for e in gpu):
        raise ValueError("Device event crosses an inference boundary")
    phase, gap, detail, sync, launches = sweep(host, gpu, lo, hi)
    kernels = kernel_origins(host, gpu, launches)
    window = end(tail) - lo
    busy = union_duration((start(e), end(e)) for e in gpu)
    kernel = union_duration(pair for group in kernels.values() for pair in group)
    # Within the archived traces, kernels run serially. Reject overlap before adding groups.
    check_equal(
        sum(union_duration(group) for group in kernels.values()), kernel, "overlapping kernel groups"
    )
    check_equal(100 * kernel / window, old["device_kernel_pct"], "kernel coverage")
    check_equal(100 * busy / window, old["device_busy_pct"], "device coverage")
    check_equal(sum(len(x) for x in kernels.values()), old["launch_calls_per_batch"], "launch count")
    check_equal(sum(v["count"] for v in sync.values()), old["sync_calls_per_batch"], "sync count")
    check_equal(sum(v.total() for v in phase.values()), hi - lo, "host closure")
    check_equal(
        sum(v.total() for v in gap.values())
        + union_duration((start(e), min(end(e), hi)) for e in gpu if start(e) < hi),
        hi - lo,
        "gap closure",
    )
    for key in HOST_CLASSES:
        total = sum(v[key] for v in phase.values())
        check_equal(total / (hi - lo) * 100, old[f"host_{key}_pct"], f"host {key}")
        if key in detail:
            check_equal(detail[key].total(), total, f"detail {key}")
    loop = ("decoder_forward", "select_action", "environment_step", "loop_other")
    loop_ms = sum(phase[k].total() for k in loop) / 1000
    check_equal(loop_ms, unique(host, "decode_loop")["dur"] / 1000, "loop closure")
    loop_kernel = sum(union_duration(v) for (p, _, _), v in kernels.items() if p in loop)
    summary = dict(
        steps=steps,
        host_ms=(hi - lo) / 1000,
        device_window_ms=window / 1000,
        loop_ms=loop_ms,
        loop_host_pct=100 * loop_ms / old["trace_host_ms_per_batch"],
        loop_launches=sum(len(v) for (p, _, _), v in kernels.items() if p in loop),
        loop_kernel_pct=100 * loop_kernel / kernel,
        **submission_gaps(host, gpu),
        device_active_ms=busy / 1000,
        kernel_ms=kernel / 1000,
        **{
            f"{g}_ms": sum(
                union_duration(times) for (_, group, _), times in kernels.items() if group == g
            )
            / 1000
            for g in [*GROUPS, "other"]
        },
    )
    summary["matrix_attention_kernel_pct"] = 100 * summary["matrix_attention_ms"] / summary["kernel_ms"]
    return {
        "summary": [summary],
        "phases": [
            dict(
                phase=p,
                host_ms=row.total() / 1000,
                host_pct=100 * row.total() / (hi - lo),
                **{f"{k}_ms": row[k] / 1000 for k in HOST_CLASSES},
                launches=sum(len(v) for (s, _, _), v in kernels.items() if s == p),
                kernel_ms=sum(union_duration(v) for (s, _, _), v in kernels.items() if s == p) / 1000,
            )
            for p, row in phase.items()
        ],
        "gaps": [
            {"host_class": k, "no_device_event_ms": sum(r[k] for r in gap.values()) / 1000}
            for k in HOST_CLASSES
        ],
        "sync": [
            {
                "phase": p,
                "enclosing_op": op,
                "nearest_frame": frame,
                "api": api,
                "calls": r["count"],
                "api_ms": r["us"] / 1000,
            }
            for (p, op, frame, api), r in sync.items()
        ],
        "host_detail": [
            {"host_class": k, "label": label, "exclusive_ms": value / 1000}
            for k, rows in detail.items()
            for label, value in rows.most_common()
        ],
        "kernels": [
            {
                "launch_phase": p,
                "group": g,
                "op": op,
                "kernels": len(v),
                "kernel_ms": union_duration(v) / 1000,
            }
            for (p, g, op), v in kernels.items()
        ],
    }


def collect(root, anchor_only=False):
    manifest = Path(__file__).resolve().parents[1] / "results/SHA256SUMS"
    hashes = {
        path: digest for digest, path in (line.split() for line in manifest.read_text().splitlines())
    }
    tables = defaultdict(list)
    gpu_uuid = None
    for campaign, (path, cases) in CAMPAIGNS.items():
        if anchor_only and campaign != "initial":
            continue
        profile = root / path
        run = read_json(profile / "run.json")
        cal = read_json(profile / "calibration.json")
        # Match hardware across campaigns without embedding a workstation ID
        # in the public code. The archive hashes pin the calibration files.
        if gpu_uuid is None:
            gpu_uuid = cal["environment"]["gpu_uuid"]
        if (
            run["status"] != "ok"
            or run["measurement"] is not True
            or run["execution"] != "eager_fp32"
            or run["calibration_sha256"] != sha(profile / "calibration.json")
            or cal["calibration"]["status"] != "reference"
            or cal["measurement"] is not True
            or not gpu_uuid
            or cal["environment"]["gpu_uuid"] != gpu_uuid
            or run["rl4co"]["git_tree"] != "194dc6ae564df2c836c8f3da1ce2496ed983c477"
            or run["checkpoint"]["sha256"]
            != "3b3ee6526580b8a8c2d3071bda574cd4baf2a44666b8d8998367a26954c213c3"
        ):
            raise ValueError(f"Unexpected provenance in {path}")
        for name in cases:
            folder = profile / name
            files = [folder / f for f in ("trace.json", "timings.jsonl", "routes.jsonl", "case.json")]
            files.extend([profile / "run.json", profile / "calibration.json"])
            for file in files:
                if sha(file) != hashes[file.relative_to(root).as_posix()]:
                    raise ValueError(f"Archived file checksum mismatch in {file}")
            case = read_json(folder / "case.json")
            expected_name = f"n{case['n']}-b{case['b']}-k1"
            if case["decode_type"] != "greedy" or case["k"] != 1 or name != expected_name:
                raise ValueError(f"Case identity mismatch in {folder}")
            if (
                name not in run["cases"]
                or case["status"] != "ok"
                or case["profile_batches"] != 1
                or case["num_timed_batches"] != 32
            ):
                raise ValueError(f"Incomplete case in {folder}")
            old = case_metrics(folder, case, measurement=True)
            if old["timed_batches"] != 32 or old["trace_batches"] != 1:
                raise ValueError(f"Unexpected number of passes in {folder}")
            result = analyse(folder, case, old)
            result["summary"][0].update({k: v for k, v in old.items() if k != "case"})
            for key, rows in result.items():
                tables[key].extend(dict(campaign=campaign, case=name, **row) for row in rows)
            print(f"{campaign} {name} verified", flush=True)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="nco-bench-work root or local copy of the selected cases"
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for derived CSVs")
    parser.add_argument(
        "--anchor-only", action="store_true", help="Only the original November reference"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    tables = collect(args.root.resolve(), args.anchor_only)
    args.output.mkdir(parents=True)
    for key, rows in tables.items():
        with (args.output / f"{key}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
