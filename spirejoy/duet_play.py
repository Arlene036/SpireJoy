"""Run a local matched Duet policy with the frozen simulator and score files."""

import argparse
import json
from pathlib import Path

from duet_reward import Duet, evidence
from duet_trial import NEW, ROOT
from soft_play import play
from v9_collect import ACTOR, ROLES, digest


def run(folder, role, opening, *, full=False, allowed=NEW):
    d = json.loads((folder / "summary.json").read_text())
    head = d["head"]
    cfg = head.get("parent", head)["config"]
    parent = cfg["parent"]
    here = Path(__file__).resolve().parent
    if (
        d["label"] not in allowed
        or parent["simulator"] != digest(ACTOR)
        or cfg["reward"] != digest(here / "duet_reward.py")
        or parent["scorer"] != digest(here / "reprise_reward.py")
        or parent["reward_code"] != digest(here / "cascade_reward.py")
        or parent["recurrence"] != digest(here / "results/reprise-knots.json")
        or parent["cascade"] != digest(here / "results/cascade-knots.json")
        or d["objective"] != ("win" if d["label"].endswith("_win") else "duet")
    ):
        raise ValueError("simulator or model mismatch")
    g = play(folder, role, opening)
    if full:
        return g
    rule = Duet(role)
    s = rule.base.target(g)
    win = int(g["won"])
    link, counts = evidence(g)
    return {
        "policy": d["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "pulse_times_win": s,
        "proxy_high": s >= rule.base.reference["cut"],
        "terminal_reward": win
        if d["label"].endswith("_win")
        else 0.2 * win + 0.8 * rule.target(g),
        "complement": link,
        "damage": counts,
    }


def main(runner=run, default=ROOT / "duet"):
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=default)
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            runner(args.folder, args.role, args.opening, full=args.full),
            indent=None if args.full else 2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
