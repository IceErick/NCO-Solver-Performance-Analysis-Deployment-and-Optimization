# Dense T2 sweep on one RTX 4090

| Sweep | Values | Fixed settings |
| --- | --- | --- |
| Instance size | 100 through 1,000, step 20 | Batch 16, ordinary greedy |
| Batch size | 1, 8, 16, 24, 32, 40, 48, 56, 64 | TSP-100, ordinary greedy |
| Decoding budget | 1, 4, 8, 12, 16 | TSP-100, batch 16, forced-start greedy |

The size and batch slices share their ordinary greedy anchor. In the decoding
slice, the one-start case forces node 0 as the first choice, using the same
start-node rule as the larger budgets. RL4CO retains its native specialisation
for a single candidate. The total is 59 configurations. The three slices
measure main effects at their anchors. They do not estimate interactions.

Each configuration gets four warmup batches and 32 timed batches per block.
There are three blocks with reproducible, shuffled case orders. The first
block also captures one separate CPU/CUDA trace per configuration. The blocks
record 5,664 batch timings if all cases complete. The report summarizes
variation across blocks rather than treating them as independent hardware
replications.

A fixed pool has 2,048 graphs of 1,000 cities. For a given graph, TSP-`n` uses
its first `n` cities. This holds the sampled prefixes and the checkpoint fixed
across the size sweep. The batches are contiguous and successive blocks
advance their starting position. Batch sizes may see different numbers of
distinct instances, so pair instance IDs when comparing route quality. This is a
new input pool, separate from the November reference sets. TSP-100 is the
checkpoint's training size. Larger points measure inference scaling of the same
policy outside that training size, not an optimality comparison.

## Execute

Run from the project checkout with the existing CUDA-capable `rl4co` Conda
environment and the converted TSP-100 checkpoint. Select the same idle
physical GPU throughout. The [November runbook](RUN_NOVEMBER.md) explains
initial setup and conversion if needed.

```bash
set -e
conda activate rl4co
work="$HOME/fyp/nco-bench-work"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
run="$work/dense-t2-$(date -u +%Y%m%dT%H%M%SZ)"
python -B rl4co-bench/profiling/prepare_dense.py --output "$run/design"
git rev-parse HEAD > "$run/git-commit.txt"

for i in 1 2 3; do
  if [ "$i" = 1 ]; then
    calibration=(--enrol-reference)
  else
    calibration=(--reference "$run/block-1/calibration.json")
  fi
  python -B rl4co-bench/run_session.py --output "$run/block-$i" \
    "${calibration[@]}" --config "$run/design/block-$i.json" \
    --nested-tsp "$run/design/pool.npy" \
    --checkpoint "$work/am-tsp100-rl4co.pt" \
    --checkpoint-source 'Kool et al. ICLR 2019, TSP-100, epoch 99 (c9abf41)'
done
python -B rl4co-bench/profiling/summarize_dense.py "$run"
```

Each block leaves its calibration, actual case order, unprofiled timings
and validated tours. Block 1 also preserves raw Chrome traces. The existing
calibration gate records and stops on a drift flag. Keep that record and
review the environment before retrying into a fresh block directory.
The final report under `dense-report/` provides the combined CSV and figure.

## Batch size and starts follow-up

Use a fresh campaign directory and the same physical GPU UUID and checkpoint
as the dense result. Pass `--design batch-starts` to both `prepare_dense.py`
and `summarize_dense.py`; the other commands above are the same. This repeats
17 batch sizes (1 and 4 through 64 in steps of 4) and all 16 integer start
budgets at TSP-100. Keep all three blocks, the same pinned input pool, and
the same calibration requirements. No city-size cases are added.

The final `batch-starts-report/` holds 33 configurations and up to 3,168
unprofiled batch timings. The figure includes throughput for the batch-size
sweep and paired-input tour length for the starts sweep. It describes this
follow-up campaign separately from the earlier dense sweep.
