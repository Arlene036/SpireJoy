"""Run an exported actor followed by the independent scorer, from the local bundle."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("Ironclad", "Silent"))
    cli.add_argument("opening", type=int)
    cli.add_argument(
        "--policy", choices=("binary", "win17", "joy16", "joy17"), default="joy17"
    )
    cli.add_argument("--trace", type=Path, help="save one fresh JSONL trajectory")
    cli.add_argument(
        "--loops", type=Path, help="save a new JSON file with both boss audits on a win"
    )
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    actor = root / args.policy
    sim = root / "simulator"
    if not sim.is_file():
        cli.error("Run this file from the unpacked local SpireJoy-Joy17 bundle.")
    if not sim.stat().st_mode & 0o100:
        sim.chmod(sim.stat().st_mode | 0o100)
    blob = subprocess.check_output(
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
        ]
    )
    if args.trace is not None:
        with args.trace.open("xb") as f:
            f.write(blob)
    subprocess.run(
        [sys.executable, "-I", "-S", root / "JoyRM-16.pyz", "--pretty"],
        input=blob,
        check=True,
    )
    g = json.loads(blob)
    if args.loops is not None:
        sys.path[:0] = [str(root / "JoyRM-16.pyz"), str(root)]
        from mesh_loop import inspect

        rows = [inspect(b) for b in g["bosses"].values()] if g["won"] else []
        with args.loops.open("x") as f:
            json.dump({"won": g["won"], "bosses": rows}, f, indent=2)
    print(
        f"{args.policy} · {args.role} · {args.opening} · floor {g['floor']} · won={g['won']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
