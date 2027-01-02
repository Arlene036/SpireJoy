"""Freeze guard's runtime and change only the two private Transformer towers."""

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
import g135_play as prev
from g53_screen import execute
from g65_play import Actor
from g136_open import TEST
from v8_collect import digest

BASE = Path("runs/g136")
REF = prev.REF
NEW = ("shuffle", "reverse", "local", "soft")
NAMES = ("guard", *NEW)
NORMAL = (*REF, "first", *NAMES)
RAW = ("guard_net", "reverse_net")
HALF = ("guard_half", "reverse_half", "soft_half")
ARMS = {
    k: Actor(
        k.removesuffix("_net").removesuffix("_half"),
        horizon="none" if k in RAW else "long",
    )
    for k in (*NORMAL, *RAW, *HALF)
}
PAIRS = [
    ("practice", "binary"),
    ("reverse", "shuffle"),
    ("reverse", "local"),
    ("reverse", "guard"),
    ("reverse", "first"),
    ("reverse", "binary"),
    ("shuffle", "guard"),
    ("soft", "reverse"),
    ("reverse_net", "guard_net"),
    ("reverse", "reverse_net"),
    ("guard_half", "guard"),
    ("reverse_half", "reverse"),
    ("soft_half", "soft"),
    ("soft_half", "reverse_half"),
]
BIN = prev.BIN


def gains(k):
    return [500000 if k in HALF else 1000000] * 2


def folder(a):
    if a.arm in prev.ARMS:
        return prev.folder(a)
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "fitted"


def settings(k, h, s, audit=True):
    if k in HALF:
        c, e = settings(k.removesuffix("_half"), h, s, audit)
        config = e["SPIRE_BLIND51"]
        if len(config.split(",")) != 8:
            raise ValueError("wrong gain")
        return c, e | {"SPIRE_BLIND51": config + ",500000,500000"}
    if k in prev.ARMS:
        return prev.settings(k, h, s, audit)
    with patch.multiple(template, ARMS=ARMS, folder=folder):
        return template.settings(k, h, s, audit)


def stamp(k):
    if len(set(TEST)) != 1000 or min(TEST) <= max(prev.TEST):
        raise ValueError("overlap")
    if k in prev.ARMS:
        out = prev.stamp(k)
    else:
        with patch.multiple(stamps, ARMS=ARMS, folder=folder, settings=settings):
            out = stamps.stamp(k)
    out["code"].update(
        {
            p: digest(Path(p))
            for p in (
                "g136_play.py",
                "g136_open.py",
                "g135_play.py",
                "GRAPH136_PLAN.md",
                "g134_play.py",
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
