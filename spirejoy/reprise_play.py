"""Play solo A10 and audit an Orbit, Reprise or matched control export."""

import argparse
import json
from pathlib import Path

from accord_play import run as control
from cascade_reward import KNOTS, normalize, observe
from reprise_reward import KNOTS as REFERENCE
from reprise_reward import Reprise
from reprise_reward import observe as repeat
from reprise_trial import ROOT
from soft_play import play
from v9_collect import ACTOR, ROLES, digest


def run(folder, role, opening, *, full=False):
    meta = json.loads((folder / "summary.json").read_text())
    if meta["label"] in ("accord", "paired_win"):
        return control(folder, role, opening, full=full)
    binary = meta["label"] == "orbit_win"
    if (
        meta["label"] not in ("reprise", "orbit", "orbit_win")
        or meta["objective"] != ("win" if binary else "reprise")
        or meta["config"]["scorer"]
        != digest(Path(__file__).with_name("reprise_reward.py"))
        or meta["config"]["recurrence"] != digest(REFERENCE)
        or meta["retention"] != 1
        or meta["alpha"] != (0.0 if binary else 0.8)
        or meta["config"]["cascade"] != digest(KNOTS)
        or meta["config"]["reward_code"]
        != digest(Path(__file__).with_name("cascade_reward.py"))
        or meta["config"]["simulator"] != digest(ACTOR)
    ):
        raise ValueError("checkpoint, simulator or terminal score mismatch")
    g = play(folder, role, opening)
    if full:
        return g
    rule = Reprise(role)
    s = rule.base.target(g)
    c, stats = observe(g)
    c = normalize(c, rule.parent.q)
    raw, facts = repeat(g)
    return {
        "policy": meta["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "pulse_times_win": s,
        "cascade_times_win": c,
        "repeat_events": facts,
        "repeat_times_win": normalize(raw, rule.q),
        "terminal_reward": int(g["won"])
        if binary
        else 0.2 * int(g["won"]) + 0.8 * rule.target(g),
        "proxy_high": bool(g["won"] and s >= rule.base.reference["cut"]),
        "events": stats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=ROOT / "reprise")
    cli.add_argument("--full", action="store_true")
    a = cli.parse_args()
    print(
        json.dumps(
            run(a.folder, a.role, a.opening, full=a.full),
            indent=None if a.full else 2,
            allow_nan=False,
        )
    )
