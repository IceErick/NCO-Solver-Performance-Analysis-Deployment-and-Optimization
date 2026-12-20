# Attention Model inference for the Travelling Salesman Problem

This project studies how long a pre-trained Attention Model takes to solve a batch of Euclidean TSP instances on one NVIDIA GeForce RTX 4090. The baseline uses the [published TSP-100 checkpoint](https://github.com/wouterkool/attention-learn-to-route/tree/c9abf41ac2f878a55b20dc7e829bc942bb999631/pretrained/tsp_100), [RL4CO](rl4co/rl4co/models/zoo/am/policy.py), eager FP32 execution and ordinary greedy decoding. The model chooses every city, including the first.

## Aim

To characterize the inference latency and performance bottlenecks of a pre-trained Attention Model for the Travelling Salesman Problem across varying batch sizes and instance sizes, to quantify the latency reduction achievable through targeted system-level optimizations without compromising solution quality, and to identify the most effective inference configurations under different workload conditions.

## Objectives and evidence

| Objective | How to evaluate it | Current evidence |
| --- | --- | --- |
| Measure how latency changes with the number of cities *N* and batch size *B*. | Report median and p95 latency per batch, plus completed instances per second. | [7,008 unprofiled batches](rl4co-bench/results/timings.csv) across [63 distinct workload pairs](rl4co-bench/results/cases.csv). |
| Locate the bottlenecks. | Attribute host work and GPU activity separately. Follow the encoder, decoder, action selection and environment updates. | 77 instrumented replays, including [seven detailed decompositions](rl4co-bench/results/traces/summary.csv). |
| Quantify the effect of targeted system changes while preserving solution quality. | Compare one change at a time with a matched eager run. Validate every tour and compare closed-tour lengths on identical instances. | Baseline only. Speedup and quality preservation remain untested. |
| Select an inference configuration for a workload. | At a fixed *N*, compare batch latency for latency-sensitive requests and throughput under a stated p95 limit for bulk work. Exclude configurations that fail the quality check. | The data covers two slices of the workload space. A general selection rule requires further measurements. |

## What the baseline covers

| Campaign in the CSV files | Workloads | Blocks | Input source |
| --- | --- | ---: | --- |
| `initial` | *N* = 50, 100, 200 at *B* = 16 and *B* = 1, 8, 16, 64 at *N* = 100 | 1 | [1,024 fixed instances per size](rl4co-bench/datasets/manifest.json) |
| `size` | *N* = 100 to 1,000 in steps of 20 at *B* = 16, plus *B* = 1 and multiples of 8 through 64 at *N* = 100 | 3 | [2,048 nested instances](rl4co-bench/t2_profiling/prepare_sweep.py) |
| `batch` | *B* = 1 and multiples of 4 through 64 at *N* = 100 | 3 | The same nested pool as `size` |

These are filtered historical runs. Each retained case has 32 timed batches per block. The shared point *N* = 100, *B* = 16 occurs in all three campaigns. Keep their records separate because the first campaign uses different coordinates and each campaign has its own calibration. Only *N* = 100 has a batch-size sweep. The measurements cannot establish how the best batch size changes with *N*.

At the shared point, the decoding loop occupied **94.07–94.88%** of the instrumented host window across the three [detailed replays](rl4co-bench/results/traces/summary.csv). This identifies a place to investigate. Profiling adds overhead, and the time spent in the loop does not predict the latency saving from changing it.

## Read and verify

Start with the [code walkthrough](rl4co-bench/readcode.md) to follow one workload from its input coordinates to its CSV row. The [benchmark](rl4co-bench/) holds the experiment code. The [vendored RL4CO package](rl4co/rl4co/) preserves the model and environment implementation used by the baseline.

From the repository root, run the offline checks with Python 3.11 or later and NumPy installed.

```bash
python -B rl4co-bench/t1_setup/prepare_inputs.py verify
python -B rl4co-bench/test_benchmark.py -v
```

The checks verify the Git source tree, fixed input files, workload definitions, published timings and trace summaries. They launch no inference jobs. GitHub contains the curated tables and [checksums](rl4co-bench/results/SHA256SUMS). The full archive, including weights, per-instance routes, machine metadata and raw profiler traces, stays outside version control.

The [project license](LICENSE) and [RL4CO license](rl4co/LICENSE) apply to their respective code.
