"""Play one complete A10 simulation with the local CPU-only Scratch 28 package."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from joyrm.scratch27 import evaluate, reward

ROOT = Path(__file__).resolve().parent


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hero", choices=["Ironclad", "Silent"])
    ap.add_argument("seed", type=int)
    ap.add_argument(
        "--model",
        choices=[
            "practice",
            "strict",
            "win",
            "mid",
            "pre",
            "two",
            "cold",
            "warm",
            "joint",
            "joy",
        ],
        default="practice",
    )
    ap.add_argument("--stream", type=int, default=41)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--trace", type=Path)
    args = ap.parse_args()
    policy = ROOT / args.model
    env = dict(
        os.environ,
        SPIRE_STREAM=str(args.stream),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(policy / ("off.json" if args.no_graph else "edges.json")),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "scratch28",
                policy / "build.e2ew",
                policy / "combat.e2ew",
                args.hero,
                str(args.seed),
                "trace-eval" if args.greedy else "cal",
                "-",
            ],
            env=env,
        )
    )
    if args.trace:
        with args.trace.open("x") as f:
            json.dump(result, f)
    receipt = evaluate(result)
    print(
        json.dumps(
            {
                "hero": args.hero,
                "model": args.model,
                "seed": args.seed,
                "capped": "cap" in result,
                "floor": result["floor"],
                "deck": result["deck"],
                **receipt,
                "mixed_reward": reward(receipt, "joint"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
