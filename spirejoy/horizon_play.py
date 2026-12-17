"""Replay a complete A10 game with local Horizon weights and the original actor."""

import json
import subprocess
from pathlib import Path

from duet_play import main
from duet_reward import Duet
from horizon_collect import ROOT
from horizon_fit import ARMS
from pulse_reward import REFERENCE
from soft_fit import actor_files
from v9_collect import ACTOR, ROLES, digest


def run(folder, role, opening, *, full=False, allowed=ARMS):
    meta = json.loads((folder / "summary.json").read_text())
    files = actor_files(folder)
    cfg = meta["config"]
    if (
        meta["label"] not in allowed
        or meta["actors"] != list(map(digest, files))
        or cfg["simulator"] != digest(ACTOR)
        or cfg["reference"] != digest(REFERENCE)
        or any(
            cfg["sources"][k] != digest(Path(__file__).with_name(k + ".py"))
            for k in ("duet_reward", "pulse_reward", "cascade_reward", "reprise_reward")
        )
    ):
        raise ValueError("model or simulator mismatch")
    if role not in ROLES or type(opening) is not int or not 0 <= opening < 2**64:
        raise ValueError("choose a supported hero and unsigned 64-bit opening")
    b, c, d = files
    g = json.loads(
        subprocess.check_output(
            [ACTOR, b, c, role, str(opening), "eval", "-", "--draft", d]
        )
    )
    if "fork" in g:
        raise ValueError("unexpected fork")
    if full:
        return g
    rule = Duet(role)
    pulse = rule.base.target(g)
    return {
        "policy": meta["label"],
        "won": g["won"],
        "floor": g["floor"],
        "cards": len(g["deck"]),
        "fixed_score": pulse,
        "proxy_high": pulse >= rule.base.reference["cut"],
        "finale_score": rule.target(g),
    }


if __name__ == "__main__":
    main(run, ROOT / "horizon")
