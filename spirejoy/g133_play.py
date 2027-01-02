"""Fresh from-floor-one evaluation. Reuse the verified Scratch 130 runtime."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g131_play as old
import g132_play as previous
from g65_play import Actor
from v8_collect import digest

BASE = Path("runs/g133")
TEST = [s + i for s in (318100000, 318300000, 318500000, 318700000) for i in range(250)]
HOLD = range(319100000, 319100512)
REF = previous.REF
EXISTING = (*REF, "parent", "fixed", "branch", "aligned")
NEW = ("anchor", "limit", "guard")
CELLS = ("branch", *NEW)
NAMES = ("fixed", "aligned", *CELLS)
NORMAL = (*REF, "parent", *NAMES)
ARMS = {
    k: Actor(k.removesuffix("_net"), horizon="none" if k.endswith("_net") else "long")
    for k in (*NORMAL, *(k + "_net" for k in NAMES))
}
PAIRS = [
    ("practice", "binary"),
    ("fixed", "parent"),
    *(("guard", k) for k in NORMAL if k != "guard"),
    *((k, "fixed") for k in ("aligned", "branch", "anchor", "limit")),
    ("anchor", "branch"),
    ("limit", "branch"),
    *((k + "_net", "fixed_net") for k in NAMES if k != "fixed"),
    *(("guard_net", k + "_net") for k in NAMES if k not in ("guard", "fixed")),
    *((k, k + "_net") for k in NAMES),
]
BIN = old.BIN


def folder(a):
    if a.arm in EXISTING:
        return previous.folder(a)
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step215"


def settings(k, h, s, audit=True):
    if k in previous.ARMS:
        return previous.settings(k, h, s, audit)
    with patch.multiple(old.old, ARMS=ARMS, folder=folder):
        return old.old.settings(k, h, s, audit)


def stamp(k):
    if (
        not max(previous.HOLD) < min(TEST) <= max(TEST) < min(HOLD)
        or len(set(TEST)) != 1000
    ):
        raise ValueError("overlap")
    if k in previous.ARMS:
        r = previous.stamp(k)
    else:
        with patch.multiple(
            old.old.prev.prior, ARMS=ARMS, folder=folder, settings=settings
        ):
            r = old.old.prev.prior.stamp(k)
    r["code"].update(
        {
            f: digest(Path(f))
            for f in (
                "g133_play.py",
                "GRAPH133_PLAN.md",
                "g132_play.py",
                "GRAPH132_PLAN.md",
                "g131_play.py",
                "g130_play.py",
            )
        }
    )
    return r


def path(k, h, s):
    return BASE / "events" / k / f"{h}-{s}.z"


def file(k):
    return BASE / (k + ".jsonl")


def replay(job):
    import zlib

    from g53_screen import execute

    k, h, s = job
    if s not in TEST:
        raise ValueError("wrong seed")
    proc = execute(*settings(k, h, s))
    with patch.object(old.old.prev.g67_eval, "execute", return_value=proc):
        data = old.old.prev.g67_eval.replay(job, settings, ARMS)
    dst = path(k, h, s)
    tmp = dst.with_suffix(".tmp")
    raw = proc.stdout
    tmp.write_bytes(zlib.compress(raw.encode() if isinstance(raw, str) else raw, 1))
    tmp.replace(dst)
    data["event_hash"] = digest(dst)
    return data


def scope():
    return patch.multiple(
        old.old.prev.runner,
        ARMS=ARMS,
        BASE=BASE,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
        replay=replay,
    )


def read(k):
    with scope():
        return old.old.prev.runner.read(k)


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or ARMS:
            path(k, "Silent", 0).parent.mkdir(exist_ok=True, parents=True)
            old.old.prev.runner.play(k, int(sys.argv[1]))
