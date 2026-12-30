"""Factorial evaluation of the learned weights and search width."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g92_mix import configure
from g94_width import widen
from v8_collect import digest

BASE = Path("runs/g94")
TEST = [s + i for s in (229100000, 229300000, 229500000, 229700000) for i in range(250)]
KEYS = ("binary", "practice", "wide", "full")
STUDENTS = ("practice", "wide", "full")
ARMS = {
    **{k: Actor(k, horizon="wide") for k in (*KEYS, "base")},
    **{k + "_net": Actor(k, horizon="none") for k in STUDENTS},
    **{k + "_four": Actor(k, horizon="long") for k in STUDENTS},
    "off": Actor("full", graph=0, horizon="wide"),
    "boost": Actor("full", graph=4, horizon="wide"),
}
PAIRS = [("full", k) for k in ("practice", "binary", "wide", "base", "off")] + [
    ("boost", "full"),
    ("practice", "binary"),
    ("full", "practice_four"),
    ("wide", "practice_four"),
    *[
        (k + x, k + y)
        for k in STUDENTS
        for x, y in [("", "_four"), ("", "_net"), ("_four", "_net")]
    ],
    *[
        (k + x, j + x)
        for x in ["", "_net", "_four"]
        for k, j in [("wide", "practice"), ("full", "wide"), ("full", "practice")]
        if x or k == "wide"
    ],
]


def home(k):
    return {
        "practice": Path("runs/g92/practice"),
        "binary": Path("runs/g87/binary"),
    }.get(k, BASE / k)


def folder(cfg):
    if cfg.arm == "base":
        return Path("runs/g86/pre_j/step64")
    return home(cfg.arm) / "step128"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    cmd, env = configured(
        folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit
    )
    configure(cmd, env, "long" if a.horizon == "wide" else a.horizon)
    if a.horizon == "wide":
        widen(env)
    if a.graph == 4:
        env["SPIRE_RELATION"] = "runs/g76/boost.json"
    return cmd, env


def stamp(k):
    a = ARMS[k]
    cmd, env = settings(k, "Silent", 0)
    return {
        "key": k,
        "source": digest(folder(a) / "scratch.pt"),
        "actor": a._asdict(),
        "sampler": {n: v for n, v in env.items() if n.startswith("SPIRE_")},
        "files": {
            str(p): digest(Path(p)) for p in (*cmd[:3], cmd[-1], env["SPIRE_RELATION"])
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g94_play.py",
                "g94_eval.py",
                "g94_width.py",
                "g92_mix.py",
                "g91_eval.py",
                "g91_mix.py",
                "g90_mix.py",
                "g74_mix.py",
                "g67_eval.py",
                "g57_uid.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH94_PLAN.md",
            )
        },
    }
