"""Fresh from-floor-one evaluation. Reuse the verified Scratch 130 runtime."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g130_play as old
from g65_play import Actor
from g131_open import BASE, TEST
from v8_collect import digest

REF = old.REF
EXISTING = (*REF, "parent", "dense")
NEW = ("early", "solo", "mixed", "progress")
NAMES = ("parent", "dense", "mixed")
ARMS = {
    k: Actor(k.removesuffix("_net"), horizon="none" if k.endswith("_net") else "long")
    for k in (*EXISTING, *NEW, *(k + "_net" for k in NAMES))
}
PAIRS = [
    ("practice", "binary"),
    ("early", "dense"),
    ("solo", "early"),
    ("mixed", "solo"),
    ("mixed", "progress"),
    ("mixed", "dense"),
    ("mixed", "parent"),
    ("mixed", "practice"),
    ("mixed", "binary"),
    ("mixed_net", "parent_net"),
    ("mixed_net", "dense_net"),
    *[(k, k + "_net") for k in NAMES],
]
BIN = old.BIN


def folder(a):
    if a.arm in EXISTING:
        return old.folder(a)
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step213"


def settings(k, h, s, audit=True):
    if k in old.ARMS and ARMS[k].arm in EXISTING:
        return old.settings(k, h, s, audit)
    with patch.multiple(old, ARMS=ARMS, folder=folder):
        return old.settings(k, h, s, audit)


def stamp(k):
    if min(TEST) <= max(old.TEST) or len(set(TEST)) != 1000:
        raise ValueError("overlap")
    if k in old.ARMS and ARMS[k].arm in EXISTING:
        r = old.stamp(k)
    else:
        prior = old.prev.prior
        with patch.multiple(prior, ARMS=ARMS, folder=folder, settings=settings):
            r = prior.stamp(k)
    r["code"].update(
        {
            f: digest(Path(f))
            for f in (
                "g131_play.py",
                "g131_open.py",
                "GRAPH131_PLAN.md",
                "g130_play.py",
                "g129_play.py",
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
    with patch.object(old.prev.g67_eval, "execute", return_value=proc):
        data = old.prev.g67_eval.replay(job, settings, ARMS)
    dst = path(k, h, s)
    tmp = dst.with_suffix(".tmp")
    raw = proc.stdout
    tmp.write_bytes(zlib.compress(raw.encode() if isinstance(raw, str) else raw, 1))
    tmp.replace(dst)
    data["event_hash"] = digest(dst)
    return data


def scope():
    return patch.multiple(
        old.prev.runner,
        ARMS=ARMS,
        BASE=BASE,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
        replay=replay,
    )


def read(k):
    with scope():
        return old.prev.runner.read(k)


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or ARMS:
            path(k, "Silent", 0).parent.mkdir(exist_ok=True, parents=True)
            old.prev.runner.play(k, int(sys.argv[1]))
