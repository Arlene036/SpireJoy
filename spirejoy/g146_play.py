"""Hold search fixed, crossing coverage with supervised alternative weighting."""

import sys
import zlib
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g67_eval
import g91_eval as runner
import g124_play as stamps
import g130_play as template
import g145_play as prev
from g53_screen import execute
from g65_play import Actor
from g145_runner import BIN
from v8_collect import digest

TEST = [b + i for b in (356100000, 356300000, 356500000, 356700000) for i in range(250)]
BASE = Path("runs/g146")
REF = prev.REF
DESIGN = {
    "parent": (False, False),
    "cover": (True, False),
    "weight": (False, True),
    "joint": (True, True),
}
NEW = ("parent", "cover", "weight", "joint", "input", "bare")
NAMES = NEW
NORMAL = (*REF, *NAMES)
ARMS = {k: Actor(k, horizon="long") for k in NORMAL}
PAIRS = [
    ("practice", "binary"),
    *[("joint", k) for k in NORMAL if k != "joint"],
    ("cover", "parent"),
    ("weight", "parent"),
    ("input", "bare"),
]


def multiplier(k):
    return (1.0, 0.25) if k in NEW else (1.0, 1.0)


def material(k):
    if k not in NEW:
        raise ValueError(k)
    if k == "parent":
        return prev.material("joint")
    return BASE / ((k) + ".json")


def gains(k):
    return [1000000] * 2


def folder(a):
    if a.arm in REF:
        return prev.folder(prev.ARMS[a.arm])
    if a.arm not in NEW:
        raise ValueError(a)
    if a.arm == "parent":
        return prev.folder(prev.ARMS["joint"])
    return BASE / (a.arm if a.arm in ("weight", "cover") else "fitted")


def settings(k, h, s, audit=True):
    if k in REF:
        c, e = prev.settings(k, h, s, audit)
    else:
        with patch.multiple(template, ARMS=ARMS, folder=folder, EXISTING=()):
            c, e = template.settings(k, h, s, audit)
    c[0] = BIN
    if k in NEW:
        if any(Path(w).parent != folder(ARMS[k]) for w in c[1:3]):
            raise ValueError("mismatched tower paths")
        if e["SPIRE_BLIND51"] != "3,4,30,110,1001,150,35,4":
            raise ValueError("unexpected plan")
        code = 49
        e["SPIRE_BLIND51"] = f"3,4,30,110,1001,150,{code},4"
        e["SPIRE_RELATION"] = str(material(k))
    return c, e


def stamp(k):
    if len(set(TEST)) != 1000 or min(TEST) <= max(prev.TEST):
        raise ValueError("overlap")
    config = settings(k, "Silent", 0)
    root = folder(ARMS[k])
    with patch.multiple(
        stamps, ARMS=ARMS, folder=lambda _: root, settings=lambda *_: config
    ):
        out = stamps.stamp(k)
    out["code"].update(
        {
            p: digest(Path(p))
            for p in (
                "g145_play.py",
                "g146_play.py",
                "g140_bank.py",
                "g138_play.py",
                "GRAPH146_PLAN.md",
                "g145_runner.py",
                "g130_play.py",
            )
        }
    )
    return out


def path(k, h, s):
    return BASE / "events" / k / f"{h}-{s}.z"


def file(k):
    return BASE / (k + ".jsonl")


def replay(job):
    k, h, s = job
    if s not in TEST:
        raise ValueError("wrong opening")
    proc = execute(*settings(k, h, s))
    with patch.object(g67_eval, "execute", return_value=proc):
        data = g67_eval.replay(job, settings, ARMS)
    import json

    plain = json.loads(proc.stdout)["plain138"]
    if [r[0] for r in plain] != [r[0] for r in data["context57"]]:
        raise ValueError("missing graph-free observation")
    data["plain138"] = plain
    dst = path(k, h, s)
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(zlib.compress(proc.stdout, 1))
    tmp.replace(dst)
    data["event_hash"] = digest(dst)
    return data


def scope():
    return patch.multiple(
        runner,
        ARMS=ARMS,
        BASE=BASE,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
        replay=replay,
    )


def read(k):
    with scope():
        return runner.read(k)


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or ARMS:
            path(k, "Silent", 0).parent.mkdir(parents=True, exist_ok=True)
            runner.play(k, int(sys.argv[1]))
