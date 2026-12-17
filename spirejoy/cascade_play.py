"""Play solo A10 and audit a Cascade or matched control export."""

import argparse
import json
from pathlib import Path

from cascade_reward import KNOTS, Cascade, normalize, observe
from cascade_trial import ROOT
from compass_play import run as control
from soft_play import play
from v9_collect import ACTOR, ROLES, digest


def run(folder, role, opening, *, full=False):
    meta = json.loads((folder / "summary.json").read_text())
    if meta["label"] in ("rules", "win"):
        return control(folder, role, opening, full=full)
    if (
        meta["label"] != "cascade"
        or meta["objective"] != "cascade"
        or meta["retention"] != 1
        or meta["alpha"] != 0.8
        or meta["config"]["cascade"] != digest(KNOTS)
        or meta["config"]["reward_code"]
        != digest(Path(__file__).with_name("cascade_reward.py"))
        or meta["config"]["simulator"] != digest(ACTOR)
    ):
        raise ValueError("checkpoint, simulator or terminal score mismatch")
    g = play(folder, role, opening)
    if full:
        return g
    rule = Cascade(role)
    s = rule.base.target(g)
    c, stats = observe(g)
    c = normalize(c, rule.q)
    return {
        "policy": "cascade",
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "pulse_times_win": s,
        "cascade_times_win": c,
        "terminal_reward": 0.2 * int(g["won"]) + 0.8 * max(s, c),
        "proxy_high": bool(g["won"] and s >= rule.base.reference["cut"]),
        "events": stats,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=ROOT / "cascade")
    cli.add_argument("--full", action="store_true")
    a = cli.parse_args()
    print(
        json.dumps(
            run(a.folder, a.role, a.opening, full=a.full),
            indent=None if a.full else 2,
            allow_nan=False,
        )
    )
