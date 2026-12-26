"""Play one complete A10 simulation with the local CPU-only Scratch 43 package."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from joyrm.finish39 import adjust
from joyrm.scratch27 import evaluate
from joyrm.settled30 import credit, scalar
from joyrm.settled30 import evaluate as extended

ROOT = Path(__file__).resolve().parent


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hero", choices=["Ironclad", "Silent"])
    ap.add_argument("seed", type=int)
    ap.add_argument(
        "--model",
        choices=(
            "random43",
            "joy43",
            "strict43",
            "parent43",
            "victory43",
            "practice43",
            "combine43",
            "rank43",
        ),
        default="strict43",
    )
    ap.add_argument("--stream", type=int, default=41)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--trace", type=Path)
    args = ap.parse_args()
    policy = ROOT / args.model
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(args.stream),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(policy / ("off.json" if args.no_graph else "edges.json")),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "scratch39",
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
    adjusted = extended(result)
    # Match the held-out evaluator's addition order for exact replay.
    total = 0.0
    for _, b in sorted(result["bosses"].items(), key=lambda item: int(item[0])):
        total += scalar(credit(b)[0])
    observed = total / max(1, len(result["bosses"]))
    if not math.isclose(observed, adjusted["joy"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("inconsistent fight and run scores")
    full = extended(result, full=True)
    arm = args.model
    elite = int(
        any(b["cleared"] and b["room"] == "elite" for b in result["bosses"].values())
    )
    guarded = adjust(result, full)
    win_weight = 1 if arm in ("random43", "victory43") else 0 if arm == "joy43" else 0.5
    target = win_weight * receipt["won"] + (
        0 if arm in ("random43", "victory43") else 0.5 * full["joy"]
    )
    # Show the base terminal return separately from the temporary progress term.
    extra = (
        0.5 * min(1, full["cleared"] / 10) + 0.25 * min(2, full["acts"])
        if arm in ("parent43", "practice43", "combine43")
        else 0.0
    )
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
                "extended": observed,
                "terminal_reward": target,
                "milestone": extra,
                "training_return": target + extra,
                "victory_weight": win_weight,
                "complete_j": full["joy"],
                "guarded": guarded["joy"],
                "complete_axes": full["axes"],
                "elite_cleared": elite,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
