"""Play one complete A10 simulation with the local CPU-only Scratch 45 package."""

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
            "win45",
            "joy45",
            "strict45",
            "parent45",
            "turn45",
            "relative45",
            "clear45",
            "mixed45",
            "draft45",
            "blind45",
            "shift45",
            "joint45",
            "off45",
            "combinedBlind45",
            "heavy45",
            "zeroInput45",
        ),
        default="joint45",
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
    if (policy / "turn.json").is_file():
        env["SPIRE_TURN45"] = str(policy / "turn.json")
    if (policy / "draft.json").is_file():
        env["SPIRE_DRAFT45"] = str(policy / "draft.json")
        env["SPIRE_STATIC45"] = str(ROOT / "content.json")
    if args.no_graph or args.model == "off45":
        env["SPIRE_ZERO45"] = "1"
    if (policy / "choice").exists():
        env["SPIRE_CHOICE44"] = str(policy / "choice")
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "routed45",
                policy / "build.e2ew",
                policy / "combat.e2ew",
                args.hero,
                str(args.seed),
                "trace-eval" if args.greedy else "cal",
                "-",
                "--draft",
                policy / "draft.e2ew",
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
    elite = int(
        any(b["cleared"] and b["room"] == "elite" for b in result["bosses"].values())
    )
    guarded = adjust(result, full)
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
