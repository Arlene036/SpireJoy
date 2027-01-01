"""From-floor-one paired evaluation, preserving event evidence for each decision."""

import sys
import zlib
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g67_eval
import g91_eval as runner
import g124_play as prior
import g127_play as prev
from g26_eval import STREAM
from g53_screen import execute
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g112_entries import tune
from g122_runner import BIN
from g128_data import BASE, TEST
from v8_collect import digest

REF = ("binary", "practice")
EXISTING = (*REF, "parent")
TRAINED = ("survival", "joint")
NEW = (*TRAINED, "build_only", "combat_only")
ARMS = {k: Actor(k, horizon="long") for k in (*EXISTING, *NEW)}
PAIRS = [
    ("practice", "binary"),
    ("joint", "survival"),
    ("joint", "build_only"),
    ("joint", "combat_only"),
    ("build_only", "parent"),
    ("combat_only", "parent"),
    ("joint", "parent"),
    ("survival", "parent"),
    ("joint", "binary"),
    ("joint", "practice"),
]


def gains(k):
    return [1000000] * 2


def folder(a):
    if a.arm in EXISTING:
        return prev.folder(prev.ARMS["joint" if a.arm == "parent" else a.arm])
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step210"


def settings(k, h, s, audit=True):
    if k in EXISTING:
        return prev.settings("joint" if k == "parent" else k, h, s, audit)
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", True, audit)
    configure(c, e, a.horizon)
    route(e, "fixed")
    tune(e, "saving")
    c[0] = BIN
    return c, e


def stamp(k):
    if len(set(TEST)) != 1000 or set(TEST).intersection(prev.TEST):
        raise ValueError("test overlap")
    if k in EXISTING:
        record = prev.stamp("joint" if k == "parent" else k)
    else:
        with patch.multiple(prior, ARMS=ARMS, folder=folder, settings=settings):
            record = prior.stamp(k)
    record["code"].update(
        {
            f: digest(Path(f))
            for f in (
                "GRAPH128_PLAN.md",
                "g128_data.py",
                "g128_play.py",
                "g67_eval.py",
            )
        }
    )
    return record


def path(k, h, s):
    return BASE / "events" / k / f"{h}-{s}.z"


def run(job):
    k, h, s = job
    if s not in TEST:
        raise ValueError("wrong seed")
    proc = execute(*settings(k, h, s))
    with patch.object(g67_eval, "execute", return_value=proc):
        data = g67_eval.replay(job, settings, ARMS)
    dst = path(k, h, s)
    tmp = dst.with_suffix(".tmp")
    raw = proc.stdout
    tmp.write_bytes(zlib.compress(raw.encode() if isinstance(raw, str) else raw, 1))
    tmp.replace(dst)
    data["event_hash"] = digest(dst)
    return data


def binding():
    return patch.multiple(
        runner,
        BASE=BASE,
        ARMS=ARMS,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
        replay=run,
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
        for k in sys.argv[2:] or ARMS:
            path(k, "Silent", 0).parent.mkdir(exist_ok=True, parents=True)
            runner.play(k, int(sys.argv[1]))
