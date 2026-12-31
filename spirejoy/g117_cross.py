"""Post-hoc factorial swap of exported inference towers, on the full matched panel."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import numpy as np

import g91_eval as runner
import g117_play as suite
from g26_eval import HEROES, encode
from g65_panel import paired
from v8_collect import digest

SWAPS = {"build_only": ("rescue", "parent"), "combat_only": ("parent", "rescue")}
ARMS = {k: suite.ARMS[a] for k, (a, b) in SWAPS.items()}
RESULT = Path("results/graph117-cross.json")


def settings(k, h, s, audit=True):
    a, b = SWAPS[k]
    c, e = suite.settings(a, h, s, audit)
    d, f = suite.settings(b, h, s, audit)
    if digest(Path(e["SPIRE_RELATION"])) != digest(Path(f["SPIRE_RELATION"])):
        raise ValueError("different graph weights")
    f = dict(f, SPIRE_RELATION=e["SPIRE_RELATION"])
    if {v: w for v, w in e.items() if v.startswith("SPIRE_")} != {
        v: w for v, w in f.items() if v.startswith("SPIRE_")
    }:
        raise ValueError("different non-actor treatment")
    if c[2] == d[2] or c[-1] != c[1] or d[1] != d[-1]:
        raise ValueError("wrong exports")
    c[2] = d[2]
    return c, e


def stamp(k):
    a, b = SWAPS[k]
    return {
        "build": suite.stamp(a),
        "combat": suite.stamp(b),
        "key": k,
        "code": digest(Path(__file__)),
    }


def binding():
    return patch.multiple(
        runner,
        BASE=suite.BASE,
        TEST=suite.TEST,
        ARMS=ARMS,
        settings=settings,
        stamp=stamp,
    )


def read(k):
    if k not in SWAPS:
        return suite.read(k)
    with binding():
        return runner.read(k)


def effects(x, b, c, y):
    return {
        "build": (b - x + y - c) / 2,
        "combat": (c - x + y - b) / 2,
        "interaction": y - b - c + x,
        "both": y - x,
        "build_old_combat": b - x,
        "build_new_combat": y - c,
        "combat_old_build": c - x,
        "combat_new_build": y - b,
    }


def report():
    keys = ("parent", *SWAPS, "rescue")
    data = {k: read(k) for k in keys}
    out = {
        "models": {k: stamp(k) for k in SWAPS},
        "files": {k: digest(suite.file(k)) for k in keys},
    }
    for h in HEROES:
        out[h] = {}
        for f in (
            "act1",
            "act2",
            "won",
            "complete_j",
            "skip_fraction",
            "elite_reach",
            "elite_clear",
            "boss_reach",
            "size",
            "cap",
        ):
            values = {
                k: np.asarray([r[f] for r in d[h]], float) for k, d in data.items()
            }
            if any(
                len(v) != len(suite.TEST) or not np.isfinite(v).all()
                for v in values.values()
            ):
                raise ValueError("incomplete factorial")
            out[h][f] = {
                "means": {k: float(np.mean(x)) for k, x in values.items()},
                "effects": {t: paired(x) for t, x in effects(*values.values()).items()},
            }
    return out


def checkpoints():
    return {k: (*settings(k, "Silent", suite.TEST[0], False), read(k)) for k in SWAPS}


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in SWAPS:
            runner.play(k, int(sys.argv[1]))
    report_data = report()
    RESULT.write_text(encode(report_data) + "\n")
    for h in HEROES:
        print(h, report_data[h]["act1"])
