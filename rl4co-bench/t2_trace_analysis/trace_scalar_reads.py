"""Count CPU tensor scalar reads in one ordinary-greedy TSP-100 batch, without timing."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t2_profiling"))
from run_profile import (
    BENCH,
    SOURCE,
    Case,
    checkpoint_policy,
    inference,
    sha256,
    validate_routes,
)

CASE = Case(100, 16, 1, "greedy")
SEED = 73911
# Inference mode can expose item and is_nonzero directly, without decomposing
# them into _local_scalar_dense. Dispatch mode observes the outer operation.
READS = (
    torch.ops.aten.item.default,
    torch.ops.aten.is_nonzero.default,
    torch.ops.aten._local_scalar_dense.default,
)


class ScalarReads(TorchDispatchMode):
    """Attribute each observed read to the nearest vendored Python caller."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in READS:
            frame = sys._getframe(1)
            while frame:
                path = Path(frame.f_code.co_filename)
                if path.is_relative_to(SOURCE / "rl4co"):
                    site = (
                        path.relative_to(BENCH.parent).as_posix(),
                        frame.f_lineno,
                        frame.f_code.co_name,
                    )
                    break
                frame = frame.f_back
            else:
                site = (None, None, None)
            self.counts[(*site, str(func))] += 1
        return func(*args, **(kwargs or {}))


def diagnose(checkpoint: Path | None) -> dict:
    if not __debug__:
        raise RuntimeError("Python assertions must stay enabled for this diagnostic")
    sys.path.insert(0, str(BENCH / "t1_setup"))
    from prepare_inputs import load_instance_set, verify_rl4co

    pin = verify_rl4co()
    arrays, manifest = load_instance_set("tsp100")
    sys.path.insert(0, str(SOURCE))
    import rl4co

    if not Path(rl4co.__file__).resolve().is_relative_to(SOURCE):
        raise RuntimeError("RL4CO import does not match the verified source")
    from rl4co.envs.routing.tsp.env import TSPEnv
    from rl4co.models.zoo.am import AttentionModelPolicy
    from tensordict import TensorDict

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    policy = AttentionModelPolicy(env_name="tsp").cpu().float().eval()
    if checkpoint:
        provenance = checkpoint_policy(torch, policy, checkpoint, trust_checkpoint=False)
        if provenance.get("rl4co_git_tree", pin["git_tree"]) != pin["git_tree"]:
            raise ValueError("Checkpoint source pin mismatch")
    coords = torch.tensor(arrays["locs"][: CASE.b], dtype=torch.float32)
    env = TSPEnv(generator_params={"num_loc": CASE.n}, check_solution=False, seed=SEED)

    def predict():
        return inference(
            torch, TensorDict, policy, env, coords, torch.device("cpu"), CASE, annotate=False
        )

    with torch.inference_mode():
        baseline = predict()
        with ScalarReads() as reads:
            observed = predict()
    for route, reward in (baseline, observed):
        validate_routes(coords, route, reward, CASE.n)
    if not all(torch.equal(a, b) for a, b in zip(baseline, observed, strict=True)):
        raise RuntimeError("The scalar probe changed the route or reward")
    if not reads.counts:
        raise RuntimeError("No scalar reads captured. Check this PyTorch build.")

    return {
        "schema": "rl4co-bench/o2-scalars@1",
        "measurement": False,
        "device": "cpu",
        "model": "AttentionModelPolicy",
        "execution": "eager_fp32_eval_inference_mode",
        "weights": "checkpoint" if checkpoint else "seeded_random",
        "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
        "seed": SEED,
        "cpu_threads": 1,
        "interop_threads": 1,
        "assertions_enabled": True,
        "case": CASE._asdict(),
        "batches_probed": 1,
        "first_instance_index": 0,
        "tsp100_sha256": manifest["sha256"],
        "rl4co_tree": pin.get("verified_tree", pin["git_tree"]),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchrl": version("torchrl"),
        "tensordict": version("tensordict"),
        "validated_routes_per_pass": CASE.b,
        "identical_routes_and_rewards": True,
        "total_scalar_reads": reads.counts.total(),
        "nearest_rl4co_callers": [
            {"path": path, "line": line, "function": name, "op": op, "count": count}
            for (path, line, name, op), count in reads.counts.most_common()
        ],
        "limits": [
            "CPU control-flow diagnostic only. Counts do not measure CUDA synchronization, time or quality.",
            "A caller may delegate a read to another library. Counts depend on dispatch and enabled assertions.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Optional tensor-only AM checkpoint")
    parser.add_argument("--output", type=Path, help="New JSON file (defaults to stdout)")
    args = parser.parse_args()
    result = json.dumps(diagnose(args.checkpoint), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(result, file=stream)
    else:
        print(result)


if __name__ == "__main__":
    main()
