"""Freeze the nested TSP input pool and randomized orders for the dense T2 sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

CITY_COUNTS = tuple(range(100, 1001, 20))
BATCH_SIZES = (1, *range(8, 65, 8))
START_COUNTS = (1, 4, 8, 12, 16)
POOL_SIZE = 2048
POOL_SEED = 20261129
POOL_SHA256 = 'c71da38638d5a3d3cef860890b78688a45e10a916660ba1ed8ec37a161a56208'
REPEATS = 3
BATCHES = 32


def hash_coords(coords: np.ndarray) -> str:
    return hashlib.sha256(coords.tobytes(order="C")).hexdigest()


def load_pool(path: Path) -> np.ndarray:
    pool = np.load(path, allow_pickle=False)
    if pool.shape != (POOL_SIZE, CITY_COUNTS[-1], 2) or pool.dtype != np.dtype("<f4"):
        raise ValueError("Unexpected dense TSP input type or shape")
    if hash_coords(pool) != POOL_SHA256:
        raise ValueError("Dense TSP pool checksum mismatch")
    return pool


def cases() -> list[dict]:
    return [
        *[dict(n=n, b=16, k=1) for n in CITY_COUNTS],
        *[dict(n=100, b=b, k=1) for b in BATCH_SIZES if b != 16],
        *[dict(n=100, b=16, k=k, decode_type="multistart_greedy") for k in START_COUNTS],
    ]


def config(block: int) -> dict:
    order = cases()
    random.Random(POOL_SEED + block).shuffle(order)
    return {
        "schema": "rl4co-bench/profile-sweep@1",
        "seed": 73911,
        "cpu_threads": 1,
        "warmup_batches": 4,
        "timed_batches": BATCHES,
        "profile_batches": int(block == 1),
        "first_batch": (block - 1) * BATCHES,
        "cases": order,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New design directory")
    args = parser.parse_args()
    target = args.output
    target.mkdir(parents=True, exist_ok=False)
    raw = np.random.PCG64(POOL_SEED).random_raw((POOL_SIZE, CITY_COUNTS[-1], 2))
    pool = ((raw >> 40).astype("<f4") * np.float32(2**-24)).astype("<f4")
    if hash_coords(pool) != POOL_SHA256:
        raise ValueError("Generated coordinates do not match the pinned pool")
    with (target / "pool.npy").open("xb") as out:
        np.save(out, pool, allow_pickle=False)
    for block in range(1, REPEATS + 1):
        (target / f"block-{block}.json").write_text(json.dumps(config(block), indent=2) + "\n")
    print(f"{len(cases())} cases, {REPEATS} blocks; {target}")


if __name__ == "__main__":
    main()
