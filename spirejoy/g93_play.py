"""Paired independent evaluation and graph crossover."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g92_mix import configure
from v8_collect import digest

BASE = Path("runs/g93")
TEST = [s + i for s in (227100000, 227300000, 227500000, 227700000) for i in range(250)]
KEYS = ("binary", "shared", "practice", "plain", "unplug", "full")
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "base") if k != "unplug"},
    **{
        k + "_net": Actor(k, horizon="none")
        for k in ("shared", "practice", "plain", "full")
    },
    "unplug": Actor("unplug", graph=0, horizon="long"),
    "enabled": Actor("unplug", horizon="long"),
    "practice_off": Actor("practice", graph=0, horizon="long"),
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
PAIRS = [
    ("full", k)
    for k in ("practice", "binary", "plain", "shared", "base", "off", "full_net")
] + [
    ("boost", "full"),
    ("plain", "shared"),
    ("practice", "plain"),
    ("practice", "shared"),
    ("plain_net", "shared_net"),
    ("practice_net", "plain_net"),
    ("full_net", "practice_net"),
    ("practice_net", "shared_net"),
    ("practice", "practice_off"),
    ("enabled", "unplug"),
    ("practice_off", "unplug"),
    ("practice", "enabled"),
]


def home(k):
    return {
        "practice": Path("runs/g92/practice"),
        "binary": Path("runs/g87/binary"),
        "shared": Path("runs/g91/shared"),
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
    configure(cmd, env, a.horizon)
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
                "g93_play.py",
                "g93_eval.py",
                "g92_mix.py",
                "g91_eval.py",
                "g91_mix.py",
                "g90_mix.py",
                "g74_mix.py",
                "g67_eval.py",
                "g57_uid.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH93_PLAN.md",
            )
        },
    }
