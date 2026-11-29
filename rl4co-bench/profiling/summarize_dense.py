"""Aggregate three dense-sweep blocks and plot latency and captured GPU activity."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from prepare_dense import BATCHES, POOL_SHA256, REPEATS, config
from run_profile import Case
from summarize import read_json, write_csv


def aggregate(root: Path) -> list[dict]:
    blocks = []
    identity = None
    for i in range(1, REPEATS + 1):
        folder = root / f"block-{i}"
        run = read_json(folder / "profile/run.json")
        calibration = read_json(folder / "calibration.json")
        plan = config(i)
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
        for metric in ("p50_ms", "p95_ms", "instances_per_second"):
            vals = [float(row[metric]) for row in ok]
            case[f"{metric}_median"] = statistics.median(vals) if vals else None
            case[f"{metric}_min"] = min(vals) if vals else None
            case[f"{metric}_max"] = max(vals) if vals else None
        for metric in ("device_busy_pct", "device_math_hint_pct", "host_python_pct",
                       "host_sync_pct", "host_launch_pct", "host_torch_runtime_pct"):
            case[metric] = float(trace[metric]) if trace.get(metric) else None
        combined.append(case)
    return sorted(combined, key=lambda row: (row["decode_type"], row["n"], row["b"], row["k"]))


def plot(rows: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_options = [
        ("n", "Cities · batch 16, greedy", dict(b=16, decode_type="greedy")),
        ("b", "Batch size · 100 cities, greedy", dict(n=100, decode_type="greedy")),
        ("k", "Starts · 100 cities, batch 16", dict(n=100, b=16, decode_type="multistart_greedy")),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.2), layout="constrained")
    fig.suptitle("Attention Model sizing sweep on one RTX 4090", fontweight="bold")
    for col, (factor, label, fixed) in enumerate(axes_options):
        group = [row for row in rows if all(row[key] == val for key, val in fixed.items())]
        group.sort(key=lambda row: row[factor])
        x = [row[factor] for row in group]
        axes[0, col].set_title(label)
        for i, metric in enumerate(("p50_ms", "p95_ms", "device_busy_pct")):
            ax = axes[i, col]
            if i < 2:
                ax.plot(x, [row[f"{metric}_median"] for row in group], ".-", color="#15696b")
                keep = [row for row in group if row[f"{metric}_median"] is not None]
                ax.fill_between([row[factor] for row in keep],
                                [row[f"{metric}_min"] for row in keep],
                                [row[f"{metric}_max"] for row in keep], alpha=0.18, color="#15696b")
            else:
                ax.plot(x, [row[metric] for row in group], ".-", color="#7a4c97")
                ax.set_xlabel(label.split(" ·")[0])
            ax.grid(alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(bottom=0)
    for i, label in enumerate(("Batch p50 (ms)", "Batch p95 (ms)", "Captured GPU window (%)")):
        axes[i, 0].set_ylabel(label)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    rows = aggregate(args.campaign)
    report = args.campaign / "dense-report"
    report.mkdir()
    write_csv(report / "cases.csv", rows)
    plot(rows, report / "sweep.png")
    complete = sum(row["blocks_ok"] == REPEATS for row in rows)
    batches = sum(row["timed_batches"] for row in rows)
    (report / "README.md").write_text(
        f"# Dense T2 results\n\n{complete}/{len(rows)} configurations completed in all {REPEATS} blocks. "
        f"{batches} unprofiled batch timings accepted.\n\n"
        "Latency curves show medians of block-level quantiles; shading shows the block minimum and maximum "
        "rather than a confidence interval. GPU and host attribution are from the first block's separate "
        "instrumented batch per case. Missing observations mark recorded OOMs.\n\n"
        "See [case metrics](cases.csv) and the [sweep figure](sweep.png).\n"
    )
    print(report)


if __name__ == "__main__":
    main()
