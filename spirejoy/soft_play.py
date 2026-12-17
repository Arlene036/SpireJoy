"""Load a matched build, draft and combat policy and run one simulator game."""

import argparse
import json
import subprocess
from pathlib import Path

from pulse_reward import REFERENCE, Pulse
from soft_fit import ROOT, actor_files
from v9_collect import ACTOR, ROLES, digest


def command(folder, role, opening):
    meta = json.loads((folder / "summary.json").read_text())
    files = actor_files(folder)
    if [digest(f) for f in files] != meta["actors"]:
        raise ValueError("policy weight mismatch")
    if meta["reference"] != digest(REFERENCE):
        raise ValueError("reward calibration differs")
    if role not in ROLES or not (0 <= opening < 2**64):
        raise ValueError("expected Ironclad or Silent and an unsigned 64-bit opening")
    build, combat, draft = files
    return [
        str(ACTOR.resolve()),
        str(build),
        str(combat),
        role,
        str(opening),
        "eval",
        "-",
        "--draft",
        str(draft),
    ]


def play(folder, role, opening):
    g = json.loads(subprocess.check_output(command(folder, role, opening)))
    if "fork" in g:
        raise ValueError("unexpected forced choice")
    return g


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("opening", type=int)
    parser.add_argument("--folder", type=Path, default=ROOT / "soft_pulse")
    parser.add_argument("--full", action="store_true")
    a = parser.parse_args()
    g = play(a.folder, a.role, a.opening)
    if a.full:
        print(json.dumps(g, allow_nan=False))
    else:
        pulse = Pulse(a.role)
        j = pulse.target(g)
        print(
            json.dumps(
                {
                    "won": g["won"],
                    "floor": g["floor"],
                    "cards": len(g["deck"]),
                    "score_times_win": j,
                    "proxy_high": bool(g["won"] and j >= pulse.reference["cut"]),
                },
                indent=2,
            )
        )
