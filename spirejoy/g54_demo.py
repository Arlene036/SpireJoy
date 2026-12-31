"""Replay one CPU-only A10 run from the local research bundle."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from joyrm.settled30 import evaluate

ROOT = Path(__file__).resolve().parent


def main():
    spec = json.loads((ROOT / "actors.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hero", choices=("Ironclad", "Silent"))
    ap.add_argument("seed", type=int)
    default_path = ROOT / "default.json"
    default = json.loads(default_path.read_text()) if default_path.exists() else "full"
    ap.add_argument("--model", choices=sorted(spec), default=default)
    ap.add_argument("--trace", type=Path)
    args = ap.parse_args()
    cfg = spec[args.model]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(cfg["env"])
    env["SPIRE_RELATION"] = str(ROOT / cfg["graph"])
    if "take" in cfg:
        env["SPIRE_TAKE74"] = str(ROOT / cfg["take"])
    if "navigation" in cfg:
        env["SPIRE_NAV53"] = str(ROOT / cfg["navigation"])
    cmd = [
        ROOT / "horizon54",
        ROOT / cfg["build"],
        ROOT / cfg["combat"],
        args.hero,
        str(args.seed),
        cfg.get("mode", "cal"),
        "-",
        "--draft",
        ROOT / cfg["draft"],
    ]
    g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
    if args.trace:
        with args.trace.open("x") as f:
            json.dump(g, f)
    v = evaluate(g, full=True)
    print(
        json.dumps(
            {
                "model": args.model,
                "hero": args.hero,
                "seed": args.seed,
                "online_search": bool(g["probes51"]),
                "won": v["won"],
                "floor": g["floor"],
                "complete_j": v["joy"],
                "axes": v["axes"],
                "deck": g["deck"],
                "picks": g["picks"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
