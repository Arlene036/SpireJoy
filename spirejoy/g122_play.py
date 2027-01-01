"""Paired A10 starts. Keep the search budget and inference temperature matched."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g120_play as prior
from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g112_entries import tune
from g122_entries import BASE, TEST
from g122_runner import BIN
from v8_collect import digest

REF = ("binary", "practice")
EXISTING = (*REF, "parent", "build_only")
NEW = ("sequence", "combat_only", "joint", "gain", "uniform")
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*EXISTING, *NEW)},
    "off": Actor("joint", graph=0, horizon="long"),
    "boost": Actor("joint", graph=4, horizon="long"),
}
PAIRS = [
    ("practice", "binary"),
    ("joint", "parent"),
    ("joint", "binary"),
    ("joint", "practice"),
    ("joint", "off"),
    ("boost", "joint"),
    ("combat_only", "parent"),
    ("build_only", "parent"),
    ("joint", "combat_only"),
    ("joint", "build_only"),
    ("sequence", "parent"),
    ("gain", "parent"),
    ("gain", "uniform"),
    ("combat_only", "sequence"),
    ("combat_only", "gain"),
]
CAL = BASE / "gains.json"


def gains(k):
    key = ARMS[k].arm
    if key in ("gain", "combat_only", "joint", "uniform"):
        x = json.loads(CAL.read_text())
        return x["uniform" if key == "uniform" else "conditional"]
    return [1000000] * 2


def folder(a):
    if a.arm in EXISTING:
        return prior.folder(prior.ARMS[a.arm])
    if a.arm in ("gain", "uniform"):
        return folder(ARMS["parent"])
    if a.arm == "combat_only":
        return folder(ARMS["sequence"])
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step204"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    if k in EXISTING:
        c, e = prior.settings(k, h, s, audit)
    else:
        c, e = configured(
            folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit
        )
        configure(c, e, a.horizon)
        route(e, "fixed")
        if a.graph == 4:
            e["SPIRE_RELATION"] = "runs/g76/boost.json"
    tune(e, "cold" if a.horizon == "none" else "saving")
    c[0] = BIN
    if k not in EXISTING:
        e["SPIRE_BLIND51"] += "," + ",".join(map(str, gains(k)))
    return c, e


def stamp(k):
    c, e = settings(k, "Silent", 0)
    files = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        files.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": ARMS[k]._asdict(),
        "source": digest(folder(ARMS[k]) / "scratch.pt"),
        "combat": digest(Path(c[2])),
        "files": {str(f): digest(Path(f)) for f in files},
        "sampler": {key: v for key, v in e.items() if key.startswith("SPIRE_")},
        "code": {
            f: digest(Path(f))
            for f in (
                "g122_play.py",
                "g122_runner.py",
                "g122_entries.py",
                "g120_play.py",
                "g119_play.py",
                "g119_entries.py",
                "g118_play.py",
                "g118_bank.py",
                "GRAPH122_PLAN.md",
                "g117_play.py",
                "g112_entries.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "joyrm/settled30.py",
                "g92_mix.py",
            )
        },
    }


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
    )


def file(k):
    return BASE / (k + ".jsonl")


def read(k):
    with binding():
        return runner.read(k)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for key in sys.argv[2:] or ARMS:
            runner.play(key, int(sys.argv[1]))
