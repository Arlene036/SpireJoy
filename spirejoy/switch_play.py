"""Run one autonomous A10 game and show the objective and frozen evaluation side by side."""

import argparse
import json
from pathlib import Path

from soft_play import play
from switch_collect import ROOT
from switch_fit import ARMS
from switch_reward import KNOTS, Relay, normalize, overlap
from v9_collect import ROLES, digest


def scores(g, role, arm):
    rule = Relay(role)
    alpha, rho = ARMS[arm]
    s = rule.base.target(g)
    x = sum(overlap(g)) / 2
    c = normalize(x, rule.reference)
    j = (1 - rho) * s + rho * c
    return {
        "policy": arm,
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "pulse_times_win": s,
        "overlap_times_win": x,
        "normalized_overlap_times_win": c,
        "terminal_reward": (1 - alpha) * int(g["won"]) + alpha * j,
        "proxy_high": bool(g["won"] and s >= rule.base.reference["cut"]),
    }


def run(folder, role, opening, *, full=False):
    meta = json.loads((folder / "summary.json").read_text())
    label = meta["label"]
    if (
        label not in ARMS
        or meta["mix"] != list(ARMS[label])
        or meta["config"]["knots"] != digest(KNOTS)
    ):
        raise ValueError("unrecognized model or calibration")
    g = play(folder, role, opening)
    return g if full else scores(g, role, label)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=ROOT / "relay")
    cli.add_argument("--full", action="store_true")
    a = cli.parse_args()
    print(
        json.dumps(
            run(a.folder, a.role, a.opening, full=a.full),
            indent=None if a.full else 2,
            allow_nan=False,
        )
    )
