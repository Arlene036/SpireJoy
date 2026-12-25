"""Play one complete A10 simulation with the local CPU-only Scratch 26 package."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from joyrm.scratch26 import ScratchJoy, reward

ROOT = Path(__file__).resolve().parent


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hero", choices=["Ironclad", "Silent"])
    ap.add_argument("seed", type=int)
    ap.add_argument(
        "--model", choices=["two", "pre", "joint", "initial", "win"], default="two"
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
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "scratch26",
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
    receipt = ScratchJoy().evaluate(result["bosses"].values())
    print(
        json.dumps(
            {
                "hero": args.hero,
                "model": args.model,
                "seed": args.seed,
                "won": result["won"],
                "floor": result["floor"],
                "deck": result["deck"],
                **receipt,
                "mixed_reward": reward("joint", result["won"], receipt["joy"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
