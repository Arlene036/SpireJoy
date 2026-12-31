"""Fresh A10 evaluations and paired combat search, graph and temperature controls."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g116_eval as prev
from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g112_entries import tune
from g117_encounters import BASE, TEST
from v8_collect import digest

REF = ("binary", "practice", "bridge")
NEW = ("imitate", "rescue")
KEYS = (*REF, "parent", *NEW)
SAVING = {"saving": "rescue", "save_ref": "imitate"}
ARMS = {
    **{k: Actor(k, horizon="long") for k in KEYS},
    **{k + "_net": Actor(k, horizon="none") for k in NEW},
    **{k: Actor(t, horizon="long") for k, t in SAVING.items()},
    "off": Actor("rescue", graph=0, horizon="long"),
    "boost": Actor("rescue", graph=4, horizon="long"),
}
PAIRS = [
    ("practice", "binary"),
    ("practice", "bridge"),
    ("imitate", "parent"),
    ("rescue", "parent"),
    ("rescue", "imitate"),
    ("rescue_net", "imitate_net"),
    ("saving", "save_ref"),
    ("rescue", "off"),
    ("boost", "rescue"),
    ("saving", "rescue"),
    ("save_ref", "imitate"),
    *((k, k + "_net") for k in NEW),
]


def folder(a):
    if a.arm in REF:
        return prev.folder(a)
    if a.arm == "parent":
        return prev.folder(prev.ARMS["control"])
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step200"


def settings(k, h, s, audit=True):
    if k in REF:
        return prev.settings(k, h, s, audit)
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, "fixed")
    if k in SAVING:
        tune(e, "saving")
    if a.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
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
        "files": {str(f): digest(Path(f)) for f in files},
        "sampler": {key: v for key, v in e.items() if key.startswith("SPIRE_")},
        "code": {
            f: digest(Path(f))
            for f in (
                "g117_play.py",
                "g117_encounters.py",
                "GRAPH117_PLAN.md",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g116_eval.py",
                "g116_play.py",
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
