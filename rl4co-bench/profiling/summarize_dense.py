"""Aggregate three dense-sweep blocks and plot latency and captured GPU activity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
from pathlib import Path

from prepare_dense import BATCHES, DESIGNS, POOL_SHA256, REPEATS, config
from run_profile import Case
from summarize import read_json, write_csv


def aggregate(root: Path, design: str = "dense") -> list[dict]:
    blocks = []
    identity = None
    reference_sha = hashlib.sha256((root / "block-1/calibration.json").read_bytes()).hexdigest()
    for i in range(1, REPEATS + 1):
        folder = root / f"block-{i}"
        run = read_json(folder / "profile/run.json")
        calibration = read_json(folder / "calibration.json")
        plan = config(i, design)
        expected_ref = None if i == 1 else reference_sha
        expected_status = "reference" if i == 1 else "pass"
        cal_checks = calibration["calibration"]
        if (cal_checks["status"] != expected_status or cal_checks["reference_sha256"] != expected_ref
                or run["calibration_sha256"] != hashlib.sha256((folder / "calibration.json").read_bytes()).hexdigest()):
            raise ValueError(f"Block {i} lacks accepted calibration for this campaign")
        expected = [Case(**row).name for row in plan["cases"]]
        if run["status"] != "ok" or not run["measurement"] or run["cases"] != expected or run["sweep"] != plan:
            raise ValueError(f"Block {i} is incomplete or does not match the frozen design")
        if any(d["pool_sha256"] != POOL_SHA256 for d in run["datasets"].values()):
            raise ValueError(f"Block {i} used a different input pool")
        current = (run["checkpoint"]["sha256"], run["rl4co"]["git_tree"], run["environment"],
                   calibration["environment"]["gpu_uuid"])
        if identity is not None and current != identity:
            raise ValueError(f"Block {i} changed the model or measurement environment")
        identity = current
        with (folder / "report/cases.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [row["case"] for row in rows] != expected:
            raise ValueError(f"Block {i} is missing summary rows")
        if any(row["status"] not in ("ok", "oom") or
               (row["status"] == "ok" and
                (int(row["timed_batches"]) != BATCHES or int(row["trace_batches"]) != plan["profile_batches"]))
               for row in rows):
            raise ValueError(f"Block {i} has invalid case evidence")
        blocks.append({row["case"]: row for row in rows})

    combined = []
    for name, trace in blocks[0].items():
        rows = [block[name] for block in blocks]
        ok = [row for row in rows if row["status"] == "ok"]
        case = {"case": name, **{key: int(trace[key]) for key in ("n", "b", "k")},
                "decode_type": trace["decode_type"], "blocks_ok": len(ok),
                "timed_batches": sum(int(row["timed_batches"]) for row in ok)}
        for metric in ("p50_ms", "p95_ms", "instances_per_second", "mean_tour_length"):
            vals = [float(row[metric]) for row in ok]
            case[f"{metric}_median"] = statistics.median(vals) if vals else None
            case[f"{metric}_min"] = min(vals) if vals else None
            case[f"{metric}_max"] = max(vals) if vals else None
        for metric in ("device_busy_pct", "device_math_hint_pct", "host_python_pct",
                       "host_sync_pct", "host_launch_pct", "host_torch_runtime_pct"):
            case[metric] = float(trace[metric]) if trace.get(metric) else None
        combined.append(case)
    return sorted(combined, key=lambda row: (row["decode_type"], row["n"], row["b"], row["k"]))


def plot(rows: list[dict], output: Path, design: str = "dense") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_options = [
        ("n", "Cities", "Batch 16, ordinary greedy", dict(b=16, decode_type="greedy")),
        ("b", "Batch size", "TSP-100, ordinary greedy", dict(n=100, decode_type="greedy")),
        ("k", "Starts", "TSP-100, batch 16, specified starts", dict(n=100, b=16, decode_type="multistart_greedy")),
    ]
    if design == "batch-starts":
        axes_options = axes_options[1:]
    fig, axes = plt.subplots(4 if design == "batch-starts" else 3, len(axes_options),
                             figsize=(11.5, 10 if design == "batch-starts" else 8.2),
                             layout="constrained")
    fig.suptitle("Attention Model inference on one RTX 4090", fontweight="bold")
    for col, (factor, label, subtitle, fixed) in enumerate(axes_options):
        group = [row for row in rows if all(row[key] == val for key, val in fixed.items())]
        group.sort(key=lambda row: row[factor])
        x = [row[factor] for row in group]
        axes[0, col].set_title(f"{label} · {subtitle}")
        metrics = [
            ("p50_ms", "Batch p50 (ms)", True),
            ("p95_ms", "Batch p95 (ms)", True),
            ("device_busy_pct", "Captured GPU window (%)", False),
        ]
        if design == "batch-starts":
            metrics.append(("instances_per_second", "Instances / second", True) if factor == "b"
                           else ("mean_tour_length", "Mean tour length", True))
        for i, (metric, ylabel, repeated) in enumerate(metrics):
            ax = axes[i, col]
            if repeated:
                values = lambda suffix: [
                    row[f"{metric}_{suffix}"] if row[f"{metric}_{suffix}"] is not None else math.nan
                    for row in group
                ]
                ax.plot(x, values("median"), ".-", color="#15696b")
                ax.fill_between(x, values("min"), values("max"), alpha=0.18, color="#15696b")
            else:
                ax.plot(x, [row[metric] for row in group], ".-", color="#7a4c97")
            if i == len(metrics) - 1:
                ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            if metric != "mean_tour_length":
                ax.set_ylim(bottom=0)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--design", choices=DESIGNS, default="dense")
    args = parser.parse_args()
    rows = aggregate(args.campaign, args.design)
    followup = args.design == "batch-starts"
    report = args.campaign / ("batch-starts-report" if followup else "dense-report")
    report.mkdir()
    write_csv(report / "cases.csv", rows)
    plot(rows, report / "sweep.png", args.design)
    complete = sum(row["blocks_ok"] == REPEATS for row in rows)
    batches = sum(row["timed_batches"] for row in rows)
    title = "T2 batch size and starts follow-up" if followup else "Dense T2 results"
    (report / "README.md").write_text(
        f"# {title}\n\n{complete}/{len(rows)} configurations completed in all {REPEATS} blocks. "
        f"{batches} unprofiled batch timings accepted.\n\n"
        "Latency curves show medians of block-level quantiles; shading shows the block minimum and maximum "
        "rather than a confidence interval. GPU and host attribution are from the first block's separate "
        "instrumented batch per case. Missing observations mark recorded OOMs.\n\n"
        + ("The batch-size sweep uses ordinary greedy at TSP-100. The starts sweep uses "
           "specified-start greedy at TSP-100 with batch size 16 and pairs the same instances "
           "across budgets within each block. Tour length is not a reference gap.\n\n" if followup else "")
        + "See [case metrics](cases.csv) and the [sweep figure](sweep.png).\n"
    )
    print(report)


if __name__ == "__main__":
    main()
