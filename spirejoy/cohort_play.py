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
    cli.add_argument("--policy", choices=("binary", "cohort"), default="cohort")
    cli.add_argument("--trace", type=Path, help="save one fresh JSONL trajectory")
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    actor = root / args.policy
    sim = root / "simulator"
    if not sim.is_file():
        cli.error("Run this file from the unpacked local SpireJoy-Cohort bundle.")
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
        [sys.executable, "-I", "-S", root / "JoyRM-10.pyz", "--pretty"],
        input=blob,
        check=True,
    )
    g = json.loads(blob)
    print(
        f"{args.policy} · {args.role} · {args.opening} · floor {g['floor']} · won={g['won']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
