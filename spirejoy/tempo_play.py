"""Run one A10 start with the exported Tempo bundle and audit its terminal reward."""

import argparse
import json
from pathlib import Path

from soft_play import play
from tempo_reward import KNOTS, Tempo, normalize, observe
from tempo_trial import ARMS, ROOT
from v9_collect import ROLES, digest


def scores(g, role, arm):
    if arm not in ARMS:
        raise ValueError("unknown experiment")
    rule = Tempo(role)
    s = rule.base.target(g)
    e = normalize(observe(g)[0], rule.q)
    w = int(g["won"])
    return {
        "policy": arm,
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "pulse_times_win": s,
        "engine_times_win": e,
        "terminal_reward": w
        if arm == "win"
        else 0.2 * w + 0.8 * (s if arm == "pulse" else max(s, e)),
        "proxy_high": bool(w and s >= rule.base.reference["cut"]),
    }


def run(folder, role, opening, *, full=False):
    meta = json.loads((folder / "summary.json").read_text())
    label = meta["label"]
    if (
        label not in ARMS
        or meta["alpha"] != (0 if label == "win" else 0.8)
        or meta["config"]["tempo"] != digest(KNOTS)
    ):
        raise ValueError("unrecognized model or calibration")
    g = play(folder, role, opening)
    return g if full else scores(g, role, label)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=ROOT / "tempo")
    cli.add_argument("--full", action="store_true")
    a = cli.parse_args()
    print(
        json.dumps(
            run(a.folder, a.role, a.opening, full=a.full),
            indent=None if a.full else 2,
            allow_nan=False,
        )
    )
