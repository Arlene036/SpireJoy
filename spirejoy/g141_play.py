"""Cross two build towers and two combat towers with identical search settings."""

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
import g140_play as prev
from g53_screen import execute
from g65_play import Actor
from g140_runner import BIN
from v8_collect import digest

TEST = [b + i for b in (341100000, 341300000, 341500000, 341700000) for i in range(250)]
BASE = Path("runs/g141")
REF = prev.REF
NEW = ("control", "combat", "build", "joint")
NAMES = ("guard", *NEW)
NORMAL = (*REF, *NAMES)
PROBES = {}
ARMS = {
    k: Actor("joint" if k in PROBES else k, horizon="long") for k in (*NORMAL, *PROBES)
}
PAIRS = [
    ("practice", "binary"),
    ("joint", "binary"),
    ("joint", "practice"),
    ("joint", "guard"),
    ("joint", "build"),
    ("joint", "combat"),
    ("joint", "control"),
    ("combat", "control"),
    ("build", "control"),
    ("control", "guard"),
    ("combat", "guard"),
    ("build", "guard"),
]


def gains(k):
    return [1000000] * 2


def folder(a):
    if a.arm in (*REF, "guard"):
        return prev.folder(a)
    if a.arm not in NEW:
        raise ValueError(a)
    if a.arm == "control":
        return prev.folder(prev.ARMS["joint"])
    return BASE / a.arm / "fitted"


def settings(k, h, s, audit=True):
    if k in (*REF, "guard"):
        c, e = prev.settings(k, h, s, audit)
    else:
        with patch.multiple(template, ARMS=ARMS, folder=folder):
            c, e = template.settings(k, h, s, audit)
    c[0] = BIN
    if k in NEW:
        if e["SPIRE_BLIND51"] != "3,4,30,110,1001,150,35,4":
            raise ValueError("unexpected plan")
        e["SPIRE_BLIND51"] = "3,4,30,110,1001,150,46,4"
    if k in PROBES:
        e["SPIRE_RELATION"] = str(folder(ARMS[k]) / (k + ".json"))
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
                "g141_play.py",
                "g140_play.py",
                "g140_bank.py",
                "g138_play.py",
                "GRAPH141_PLAN.md",
                "g140_runner.py",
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
