"""Simulate an offline graph policy. No game process or network required."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    base = Path(__file__).resolve().parent
    if not (base / "policies.json").exists():
        raise SystemExit("Run play.py from the extracted SpireToy bundle.")
    policies = json.loads((base / "policies.json").read_text())
    if "guide" in policies or "strongW" in policies:
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=["Ironclad", "Silent"])
    cli.add_argument("opening", type=int)
    cli.add_argument(
        "--policy",
        choices=policies,
        default=next(
            key
            for key in ("guide", "split", "paired", "joint", "early", "deep")
            if key in policies
        ),
    )
    cli.add_argument(
        "--scale",
        type=float,
        choices=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 8.0, 16.0),
        help="Late graph scale. Zero disables both graph paths",
    )
    cli.add_argument(
        "--trace", type=Path, help="Write one simulator record to a new file"
    )
    cli.add_argument(
        "--loops", type=Path, help="Save both boss audits to a new file on a win"
    )
    cli.add_argument(
        "--gain",
        type=float,
        choices=(0.0, 8.0, 16.0, 32.0, 64.0, 128.0),
        help="Early graph gain on a trained early policy",
    )
    cli.add_argument(
        "--prior",
        type=float,
        help="Directed prior multiplier in untempered logit units",
    )
    args = cli.parse_args()
    meta = policies[args.policy]
    actor = base / meta["actor"]
    graph = meta["relation"]
    if args.prior is not None:
        if "lambda" not in graph or not 0 <= args.prior <= 16:
            cli.error("Expected a directed policy and a weight from 0 to 16")
        graph["lambda"] = args.prior
    if args.scale is not None:
        graph["scale"] = args.scale
    if args.gain is not None:
        if "edge" not in graph:
            cli.error("This actor has no early graph parameters")
        graph["gain"] = args.gain
    if graph["scale"] == 0:
        graph["gain"] = 0.0
    sim = base / meta["engine"]
    if not sim.stat().st_mode & 0o100:
        sim.chmod(sim.stat().st_mode | 0o100)
    with TemporaryDirectory() as td:
        head = Path(td) / "relation.json"
        head.write_text(json.dumps(graph))
        raw = subprocess.check_output(
            [
                sim,
                actor / "build.e2ew",
                actor / "combat.e2ew",
                args.role,
                str(args.opening),
                "trace-eval",
                "-",
                "--draft",
                actor / "draft.e2ew",
            ],
            env=dict(os.environ, SPIRE_RELATION=str(head)),
        )
    if args.trace:
        with args.trace.open("xb") as f:
            f.write(raw)
    game = json.loads(raw)
    history = game.pop("kg")
    flips = sum(
        max(range(len(z)), key=z.__getitem__) != p[3]
        for p, (_, _, _, z, *_) in zip(game["picks"], history, strict=True)
    )
    print(
        args.policy,
        args.role,
        args.opening,
        "floor",
        game["floor"],
        "won",
        game["won"],
        "cap",
        game.get("cap"),
        "scale",
        graph["scale"],
        "early gain",
        graph.get("gain", 0),
        "local changes",
        flips,
        "/",
        len(history),
        file=sys.stderr,
    )
    package = base / ("JoyRM-17.pyz" if "guide" in policies else "JoyRM-16.pyz")
    if "aligned" in policies or (base / "JoyRM-17-uid.pyz").is_file():
        package = base / "JoyRM-17-uid.pyz"
    subprocess.run(
        [sys.executable, "-I", "-S", package, "--pretty"],
        input=json.dumps(game).encode(),
        check=True,
    )
    if args.loops:
        sys.path[:0] = [str(package), str(base)]
        from mesh_loop import inspect

        rows = [inspect(b) for b in game["bosses"].values()] if game["won"] else []
        with args.loops.open("x") as f:
            json.dump({"won": game["won"], "bosses": rows}, f, indent=2)


if __name__ == "__main__":
    main()
