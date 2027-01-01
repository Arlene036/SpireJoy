"""Confirm actor differences using paired, independent A10 starts with and without search."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g129_play as prev
from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g112_entries import tune
from g122_runner import BIN
from v8_collect import digest

BASE = Path("runs/g130")
TEST = [s + i for s in (313100000, 313300000, 313500000, 313700000) for i in range(250)]
REF = ("binary", "practice")
EXISTING = (*REF, "parent", "fused")
TRAINED = ("direct", "dense", "progress")
NAMES = ("parent", "fused", "direct", "dense")
RAW = tuple(k + "_net" for k in NAMES)
NEW = ("fused", *TRAINED)
ARMS = {
    k: Actor(k.removesuffix("_net"), horizon="none" if k in RAW else "long")
    for k in (*EXISTING, *TRAINED, *RAW)
}
PAIRS = [
    ("practice", "binary"),
    ("direct", "fused"),
    ("dense", "direct"),
    ("dense", "progress"),
    ("dense", "parent"),
    ("dense", "binary"),
    ("dense", "practice"),
    ("fused", "parent"),
    ("direct_net", "fused_net"),
    ("dense_net", "direct_net"),
    ("dense_net", "parent_net"),
    *[(k, k + "_net") for k in NAMES],
]


def folder(a):
    if a.arm in EXISTING:
        return prev.folder(prev.ARMS["joint" if a.arm == "fused" else a.arm])
    if a.arm not in TRAINED:
        raise ValueError(a)
    return BASE / a.arm / "step212"


def gains(k):
    return [1000000] * 2


def settings(k, h, s, audit=True):
    if k in EXISTING:
        return prev.settings("joint" if k == "fused" else k, h, s, audit)
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", True, audit)
    configure(c, e, a.horizon)
    route(e, "fixed")
    tune(e, "saving")
    if a.horizon == "none":
        e["SPIRE_BLIND51"] = "0," + e["SPIRE_BLIND51"].split(",", 1)[1]
    c[0] = BIN
    return c, e


def stamp(k):
    if min(TEST) <= max(prev.TEST) or len(set(TEST)) != 1000:
        raise ValueError("overlap")
    if k in EXISTING:
        result = prev.stamp("joint" if k == "fused" else k)
        result.update(key=k, actor=ARMS[k]._asdict())
    else:
        with patch.multiple(prev.prior, ARMS=ARMS, folder=folder, settings=settings):
            result = prev.prior.stamp(k)
    result["code"].update(
        {
            p: digest(Path(p))
            for p in (
                "g130_play.py",
                "GRAPH130_PLAN.md",
                "g129_play.py",
                "g129_bank.py",
                "g128_play.py",
            )
        }
    )
    return result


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
    with patch.object(prev.g67_eval, "execute", return_value=proc):
        data = prev.g67_eval.replay(job, settings, ARMS)
    dst = path(k, h, s)
    tmp = dst.with_suffix(".tmp")
    raw = proc.stdout
    tmp.write_bytes(zlib.compress(raw.encode() if isinstance(raw, str) else raw, 1))
    tmp.replace(dst)
    data["event_hash"] = digest(dst)
    return data


def scope():
    return patch.multiple(
        prev.runner,
        BASE=BASE,
        TEST=TEST,
        ARMS=ARMS,
        stamp=stamp,
        settings=settings,
        replay=replay,
    )


def read(k):
    with scope():
        return prev.runner.read(k)


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    with scope():
        for k in sys.argv[2:] or ARMS:
            path(k, "Silent", 0).parent.mkdir(exist_ok=True, parents=True)
            prev.runner.play(k, int(sys.argv[1]))
