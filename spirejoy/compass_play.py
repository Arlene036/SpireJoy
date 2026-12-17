"""Run one A10 start with the exported Compass bundle and audit its terminal reward."""

import argparse
import json
from pathlib import Path

from compass_trial import ARMS, ROOT
from soft_play import play
from tempo_play import scores
from tempo_reward import KNOTS
from v9_collect import ACTOR, ROLES, digest


def run(folder, role, opening, *, full=False):
    meta = json.loads((folder / "summary.json").read_text())
    label = meta["label"]
    if (
        label not in ARMS
        or (meta["objective"], meta["retention"]) != ARMS[label]
        or meta["config"]["simulator"] != digest(ACTOR)
        or meta["alpha"] != (0 if meta["objective"] == "win" else 0.8)
        or meta["config"]["tempo"] != digest(KNOTS)
    ):
        raise ValueError("unrecognized model or calibration")
    g = play(folder, role, opening)
    if full:
        return g
    return dict(
        scores(g, role, meta["objective"]), policy=label, retention=meta["retention"]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("opening", type=int)
    cli.add_argument("--folder", type=Path, default=ROOT / "rules")
    cli.add_argument("--full", action="store_true")
    a = cli.parse_args()
    print(
        json.dumps(
            run(a.folder, a.role, a.opening, full=a.full),
            indent=None if a.full else 2,
            allow_nan=False,
        )
    )
