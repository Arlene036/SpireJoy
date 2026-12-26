"""Play one complete A10 simulation with the local CPU-only Scratch 50 package."""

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
            "ref50",
            "win50",
            "strict50",
            "sequence50",
            "first50",
            "mixed50",
            "turn50",
            "heavy50",
            "scale50",
            "boost50",
            "blind50",
            "reach50",
            "local50",
            "control50",
        ),
        default="ref50",
    )
    ap.add_argument("--stream", type=int, default=41)
    graph = ap.add_mutually_exclusive_group()
    graph.add_argument("--no-graph", action="store_true")
    graph.add_argument("--graph-gain", type=float, choices=(1.0, 4.0))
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
    cfg = json.loads((policy / "config.json").read_text())
    env["SPIRE_TEMP47"] = str(cfg["temperature"])
    if args.graph_gain is not None:
        if args.model != "sequence50":
            ap.error("Explicit gain trials require --model sequence50")
        cfg["gain"] = args.graph_gain
    if cfg["mode"]:
        env.update(
            SPIRE_SPLIT47=cfg["mode"],
            SPIRE_GAIN47="0" if args.no_graph else str(cfg["gain"]),
        )
    for part in ("rank", "gate", "boss"):
        if (policy / (part + ".json")).exists():
            env["SPIRE_" + part.upper() + "47"] = str(policy / (part + ".json"))
    for part in ("build", "horizon", "accept"):
        if (policy / (part + ".json")).exists():
            env["SPIRE_" + part.upper() + "48"] = str(policy / (part + ".json"))
    if cfg["part"]:
        env.update(
            SPIRE_PAIR49=str(ROOT / "transfer" / cfg["part"]),
            SPIRE_WINDOW49=cfg["window"],
            SPIRE_DRAFT49=str(int(cfg["draft"])),
            SPIRE_LINK49="0" if args.no_graph else str(cfg["scale"]),
            SPIRE_AMPLITUDE49=str(cfg["amplitude"]),
        )
    if args.no_graph:
        env["SPIRE_ZERO45"] = "1"
    if (policy / "choice").exists():
        env["SPIRE_CHOICE44"] = str(policy / "choice")
    result = json.loads(
        subprocess.check_output(
            [
                ROOT / "routed50",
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
                "graph_gain_override": args.graph_gain,
                "graph_off": args.no_graph,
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
