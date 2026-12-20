"""Offline checks for the published AM/TSP baseline. No model or GPU is required."""

import csv
import hashlib
import json
import statistics
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parent
RESULTS = BENCH / "results"
sys.path.insert(0, str(BENCH / "t2_profiling"))

from prepare_sweep import DESIGNS, REPEATS, config
from run_profile import read_sweep
from summarize_profile import is_greedy, percentile95


def table(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class BenchmarkTests(unittest.TestCase):
    def test_greedy_plans(self):
        for filename in ("cuda_sweep.json", "cpu_smoke.json"):
            _, cases = read_sweep(BENCH / "configs" / filename, [])
            self.assertTrue(all(is_greedy(c._asdict()) for c in cases))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            for design in DESIGNS:
                for block in range(1, REPEATS + 1):
                    path.write_text(json.dumps(config(block, design)))
                    _, cases = read_sweep(path, [])
                    self.assertEqual(len(cases), 54 if design == "dense" else 17)
                    self.assertTrue(all(c.n == 100 or c.b == 16 for c in cases))

    def test_reject_changed_decoding(self):
        # A specified first city changes the workload even for a single tour.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            for change in ({"k": 4}, {"decode_type": "multistart_greedy"}, {"decode_type": "sampling"}):
                plan = config(1)
                plan["cases"][0].update(change)
                path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    read_sweep(path, [])

    def test_published_timings(self):
        hashes = {
            name: digest
            for digest, name in (
                line.split() for line in (RESULTS / "SHA256SUMS").read_text().splitlines()
            )
        }
        for name in ("cases.csv", "timings.csv"):
            self.assertEqual(hashlib.sha256((RESULTS / name).read_bytes()).hexdigest(), hashes[name])

        # A workload can occur in several campaigns. Pooling them would erase
        # differences in input coordinates, calibration and execution order.
        batches = defaultdict(list)
        for sample in table("timings.csv"):
            key = sample["campaign"], sample["block"], sample["case"]
            batches[key].append(sample)
        rows = table("cases.csv")
        self.assertEqual(len(rows), 219)
        self.assertEqual(len({(r["n"], r["b"]) for r in rows}), 63)
        self.assertEqual(sum(int(r["trace_batches"]) for r in rows), 77)
        for row in rows:
            self.assertTrue(is_greedy(row))
            key = row["campaign"], row["block"], row["case"]
            samples = batches.pop(key)
            self.assertEqual([int(s["batch_index"]) for s in samples], list(range(32)))
            self.assertTrue(all(s["batch_size"] == row["b"] for s in samples))
            times = [float(s["latency_ms"]) for s in samples]
            self.assertAlmostEqual(statistics.median(times), float(row["p50_ms"]))
            self.assertAlmostEqual(percentile95(times), float(row["p95_ms"]))
            throughput = 1000 * len(samples) * int(row["b"]) / sum(times)
            self.assertAlmostEqual(throughput, float(row["instances_per_second"]))
        self.assertFalse(batches)

    def test_trace_subset(self):
        summaries = table("traces/summary.csv")
        self.assertEqual(len(summaries), 7)
        for row in summaries:
            self.assertTrue(is_greedy(row))
            self.assertEqual(row["steps"], row["n"])
            phases = [
                p
                for p in table("traces/phases.csv")
                if (p["campaign"], p["case"]) == (row["campaign"], row["case"])
            ]
            self.assertAlmostEqual(sum(float(p["host_ms"]) for p in phases), float(row["host_ms"]))
            self.assertAlmostEqual(sum(float(p["kernel_ms"]) for p in phases), float(row["kernel_ms"]))


if __name__ == "__main__":
    unittest.main()
