"""Aggregate repeated TSP sweeps and plot latency, throughput and CUDA activity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
from pathlib import Path

from prepare_sweep import BATCHES, DESIGNS, POOL_SHA256, REPEATS, config
from run_profile import Case
from summarize_profile import is_greedy, read_json, write_csv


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
        if (
            cal_checks["status"] != expected_status
            or cal_checks["reference_sha256"] != expected_ref
            or run["calibration_sha256"]
            != hashlib.sha256((folder / "calibration.json").read_bytes()).hexdigest()
        ):
            raise ValueError(f"Block {i} lacks accepted calibration for this campaign")
        # Historical blocks retain their actual execution order. Check the
        # design independently of that order, then match run and CSV in order.
        recorded = run["sweep"]["cases"]
        expected = {Case(**row).name: row for row in plan["cases"]}
        order = [Case(**row).name for row in recorded]
        if (
            run["status"] != "ok"
            or run["measurement"] is not True
            or run["sweep"] != {**plan, "cases": recorded}
            or len(order) != len(expected)
            or set(order) != expected.keys()
            or any(expected[name] != row for name, row in zip(order, recorded, strict=True))
            or run["cases"] != order
        ):
            raise ValueError(f"Block {i} is incomplete or does not match the frozen design")
        sizes = {str(row["n"]) for row in recorded}
        if set(run["datasets"]) != sizes or any(
            d["pool_sha256"] != POOL_SHA256 for d in run["datasets"].values()
        ):
            raise ValueError(f"Block {i} used a different input pool")
        current = (
            run["model"],
            run["execution"],
            run["checkpoint"]["sha256"],
            run["checkpoint"]["policy_kwargs"],
            run["rl4co"]["git_tree"],
            run["environment"],
            run["datasets"],
            calibration["environment"]["gpu_uuid"],
        )
        if identity is not None and current != identity:
            raise ValueError(f"Block {i} changed the model or measurement environment")
        identity = current
        with (folder / "report/cases.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [row["case"] for row in rows] != order:
            raise ValueError(f"Block {i} summary rows do not match the recorded order")
        for row in rows:
            workload = expected[row["case"]]
            if (
                not is_greedy(row)
                or int(row["n"]) != workload["n"]
                or int(row["b"]) != workload["b"]
                or row["status"] not in ("ok", "oom")
            ):
                raise ValueError(f"Block {i} has invalid case metadata")
            if row["status"] == "ok" and (
                int(row["timed_batches"]) != BATCHES
                or int(row["timed_instances"]) != BATCHES * workload["b"]
                or int(row["trace_batches"]) != plan["profile_batches"]
            ):
                raise ValueError(f"Block {i} has invalid batch counts")
        blocks.append({row["case"]: row for row in rows})

    # Each block contributes one latency quantile. The shaded range spans
    # those block estimates. Only block 1 includes a separate profiler replay.
    combined = []
    for name, trace in blocks[0].items():
        rows = [block[name] for block in blocks]
        ok = [row for row in rows if row["status"] == "ok"]
        case = {
            "case": name,
            **{key: int(trace[key]) for key in ("n", "b", "k")},
            "decode_type": trace["decode_type"],
            "blocks_ok": len(ok),
            "timed_batches": sum(int(row["timed_batches"]) for row in ok),
        }
        for metric in ("p50_ms", "p95_ms", "instances_per_second", "mean_tour_length"):
            vals = [float(row[metric]) for row in ok]
            case[f"{metric}_median"] = statistics.median(vals) if vals else None
            case[f"{metric}_min"] = min(vals) if vals else None
            case[f"{metric}_max"] = max(vals) if vals else None
        for metric in (
            "device_busy_pct",
            "device_math_hint_pct",
            "host_python_pct",
            "host_sync_pct",
            "host_launch_pct",
            "host_torch_runtime_pct",
        ):
            case[metric] = float(trace[metric]) if trace.get(metric) else None
        combined.append(case)
    return sorted(combined, key=lambda row: (row["n"], row["b"]))


def plot(rows: list[dict], output: Path, design: str = "dense") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_options = [
        ("n", "Cities", "Batch size 16", "b", 16),
        ("b", "Batch size", "TSP-100", "n", 100),
    ]
    if design == "batch":
        axes_options = axes_options[1:]
    metrics = [
        ("p50_ms", "Batch p50 (ms)"),
        ("p95_ms", "Batch p95 (ms)"),
        ("instances_per_second", "Instances / second"),
        ("device_busy_pct", "Captured GPU activity (%)"),
    ]
    # Keep the axes two-dimensional even for the single-column batch sweep.
    fig, axes = plt.subplots(
        len(metrics),
        len(axes_options),
        squeeze=False,
        figsize=(5.8 * len(axes_options), 10),
        layout="constrained",
    )
    fig.suptitle("Greedy TSP inference with the Attention Model", fontweight="bold")
    for col, (factor, label, subtitle, fixed, value) in enumerate(axes_options):
        group = [row for row in rows if is_greedy(row) and row[fixed] == value]
        if not group:
            raise ValueError(f"No greedy TSP cases for the {factor} sweep")
        group.sort(key=lambda row: row[factor])
        x = [row[factor] for row in group]
        axes[0, col].set_title(f"{label} · {subtitle}")
        for i, (metric, ylabel) in enumerate(metrics):
            ax = axes[i, col]
            if metric == "device_busy_pct":
                ax.plot(x, [row[metric] for row in group], ".-", color="#7a4c97")
            else:
                # Missing values represent workloads that ran out of memory.
                values = {}
                for suffix in ("median", "min", "max"):
                    key = f"{metric}_{suffix}"
                    values[suffix] = [row[key] if row[key] is not None else math.nan for row in group]
                ax.plot(x, values["median"], ".-", color="#15696b")
                ax.fill_between(x, values["min"], values["max"], alpha=0.18, color="#15696b")
            if i == len(metrics) - 1:
                ax.set_xlabel(label)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(bottom=0)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--design", choices=DESIGNS, default="dense")
    args = parser.parse_args()
    rows = aggregate(args.campaign, args.design)
    report = args.campaign / f"{args.design}-report"
    report.mkdir()
    write_csv(report / "cases.csv", rows)
    plot(rows, report / "sweep.png", args.design)
    print(report)


if __name__ == "__main__":
    main()
