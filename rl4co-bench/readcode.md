# Reading the AM/TSP benchmark

Follow **`n100-b16-k1`** through the code. One call receives 16 independent sets of 100 city coordinates and returns 16 tours. The suffix `k1` keeps the historical case ID. [`read_sweep`](t2_profiling/run_profile.py#L72) also checks the decoding strategy because an older experiment could fix the first city even with one start.

## 1. Start with a session

[`run_session.py`](run_session.py#L19) checks the plan and checkpoint arguments, records the Python environment and runs calibration, inference and summarization in separate processes. A failed stage stops the session.

- [`verify_rl4co`](t1_setup/prepare_inputs.py#L62) checks the files on disk against the Git index and the expected vendor tree. The original tree ID identifies the checkpoint lineage. The current tree has a separate fingerprint because documentation, examples and packaging metadata changed. The optional [Hydra file hashes](configs/hydra_overlay.json) account for locally installed configuration files that the benchmark does not load.
- [`calibrate`](t1_setup/calibrate_session.py#L66) times repeated matrix multiplications. [`compare`](t1_setup/calibrate_session.py#L105) checks machine identity, software versions, clocks, temperature and timing drift against the first session. Start a new calibration group when the checkout or environment changes.
- [`convert_weights`](t2_profiling/convert_am_checkpoint.py#L21) maps the published model into RL4CO. For example, the original query, key and value projections become a single weight matrix. [`checkpoint_policy`](t2_profiling/run_profile.py#L168) requires the saved tensors to match the policy.

## 2. Identify the inputs

The [initial CUDA plan](configs/cuda_sweep.json) uses three [fixed NPZ files](datasets/manifest.json). [`load_instance_set`](t1_setup/prepare_inputs.py#L151) checks their exact bytes and the shape of the `locs` array. The [CPU smoke plan](configs/cpu_smoke.json) is for checking the pipeline only.

For the larger sweeps, [`prepare_sweep.py`](t2_profiling/prepare_sweep.py#L37) generates the `dense` design for the historical `size` campaign or the `batch` design for the finer batch-size curve. It shuffles each block deterministically. Both use a common pool with shape `[2048, 1000, 2]`. [Taking the first N cities](t2_profiling/run_profile.py#L388) makes smaller instances prefixes of larger ones.

[`batch_at`](t2_profiling/run_profile.py#L248) takes a complete batch and wraps around at the end of the pool. With 32 batches per block, *B* = 64 consumes all 2,048 rows in each block. At *B* = 1, three blocks cover 96 rows. Compare tour quality using matched instance IDs and coordinate hashes. The raw averages at different batch sizes can describe different sets of instances.

## 3. Follow the measured call

[`run_case`](t2_profiling/run_profile.py#L243) warms up the model, [times each call](t2_profiling/run_profile.py#L273) with a monotonic clock, then collects a [separate profiler replay](t2_profiling/run_profile.py#L290) when requested. Only the first block of each repeated campaign has traces.

| Step in [`inference`](t2_profiling/run_profile.py#L198) | What happens |
| --- | --- |
| `benchmark.h2d` | Copy a `[16, 100, 2]` coordinate tensor to the GPU and set the TensorDict device. |
| `benchmark.reset` | Build the [initial TSP state](../rl4co/rl4co/envs/routing/tsp/env.py) and mask of available cities. |
| `benchmark.policy` | [Encode](../rl4co/rl4co/models/zoo/am/encoder.py#L68) the cities once. At each of [100 steps](../rl4co/rl4co/models/common/constructive/base.py#L226), [score the remaining cities](../rl4co/rl4co/models/zoo/am/decoder.py#L156), [choose an action](../rl4co/rl4co/utils/decoding.py#L344) and [update the state](../rl4co/rl4co/envs/routing/tsp/env.py#L63). Compute the reward. |
| `benchmark.d2h` | Return the `[16, 100]` tour indices and 16 rewards to the CPU. |
| `benchmark.boundary_sync` | Wait for the device before stopping the timer. The profiler labels this wait separately. |

The timed interval excludes checkpoint loading, input generation, warm-up, trace collection, validation and file writes. It also excludes any queueing delay while requests accumulate into a batch.

[`validate_routes`](t2_profiling/run_profile.py#L223) verifies that each city occurs once and sums Euclidean edge lengths, including the last edge back to the start. The negative reward must agree with this independent calculation. The numerical tolerance in that check applies only to reward arithmetic.

## 4. Read one result

Open the [first data row](results/cases.csv#L2) and find its [32 underlying samples](results/timings.csv#L2). Join the tables on `campaign`, `block` and `case`. The `original_position` column records the one-based order before filtering. Gaps correspond to omitted cases. The raw `profile/run.json` records the original manifest hash and retained positions.

- [`case_metrics`](t2_profiling/summarize_profile.py#L182) reports the median and nearest-rank p95 of batch times. The initial anchor measured **39.21 ms p50** and **40.89 ms p95**. Throughput is total completed instances divided by total timed seconds. Dividing batch latency by 16 estimates amortized cost per instance.
- [`aggregate`](t2_profiling/summarize_sweep.py#L17) checks the plan, calibration, model and inputs across three blocks. It reports the median of block-level estimates and their observed range. The [sweep plot](t2_profiling/summarize_sweep.py#L121) shades that range. [`plot_hotspots.py`](t2_profiling/plot_hotspots.py) shows host and GPU activity on separate axes.
- [`host_ranges`](t2_trace_analysis/analyze_traces.py#L97) locates the decoder loop from recorded stack frames. [`sweep`](t2_trace_analysis/analyze_traces.py#L128) counts each host interval once. [`kernel_origins`](t2_trace_analysis/analyze_traces.py#L202) associates GPU kernels with the host phase that launched them. Host execution can overlap GPU work, so their durations cannot be added.

The [initial trace](results/traces/summary.csv#L2) took 89.85 ms on the host with instrumentation enabled. Use it to inspect [phase breakdowns](results/traces/phases.csv), [host calls](results/traces/host_detail.csv), [kernels](results/traces/kernels.csv), [synchronization](results/traces/sync.csv) and [gaps in device activity](results/traces/gaps.csv). The [CPU scalar probe](t2_trace_analysis/trace_scalar_reads.py#L64) supplies [source locations](results/traces/scalar_reads.json) for tensor reads. It cannot measure CUDA wait times.

## 5. Reproduce or extend the analysis

The [offline checks](test_benchmark.py) work with the public CSV files. With the full archive available, the following command verifies and reprocesses the seven detailed traces in a fresh temporary directory. Set `ARCHIVE` to the directory containing `initial/`, `size/` and `batch/`.

```bash
ARCHIVE=rl4co-bench/results
OUT=$(mktemp -d)
python -B rl4co-bench/t2_trace_analysis/analyze_traces.py "$ARCHIVE" --output "$OUT/traces"
```

For a future CUDA session, the [package constraints](configs/cuda.constraints) record the main versions used on the workstation. Install the matching PyTorch build first, then the vendored package. The following commands assume a fresh output path, an available GPU and the converted checkpoint in the archive. Run from the repository root.

```bash
python -m pip install -c rl4co-bench/configs/cuda.constraints -e ./rl4co
python -B rl4co-bench/run_session.py --output "$OUT/anchor" --enrol-reference \
  --checkpoint "$ARCHIVE/am-tsp100-rl4co.pt" \
  --checkpoint-source 'Kool et al., TSP-100, epoch 99 (c9abf41)' --case n100-b16-k1
```

To prepare the weights from scratch, download the [original checkpoint](https://github.com/wouterkool/attention-learn-to-route/blob/c9abf41ac2f878a55b20dc7e829bc942bb999631/pretrained/tsp_100/epoch-99.pt) and pass its path and a new output path to [the converter](t2_profiling/convert_am_checkpoint.py#L74). For repeated blocks, pass the matching `--config` and `--nested-tsp` pool, enrol block 1 and use `--reference` with that block's calibration JSON for subsequent blocks.

For an optimization comparison, hold the weights, inputs, decoding strategy, machine and timing boundary fixed. Match each baseline and candidate route by instance and batch position. Compare closed-tour lengths and report any regressions. Calculate latency reduction as `100 × (baseline p50 − candidate p50) / baseline p50` for each matched workload and report p95 separately. The existing archive contains only baseline measurements.
