"""Fixed independent starts and the 2 x 2 combat policy decomposition."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g92_mix import configure
from v8_collect import digest

BASE = Path("runs/g92")
TEST = [s + i for s in (225100000, 225300000, 225500000, 225700000) for i in range(250)]
KEYS = ("binary", "shared", "practice", "full")
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "base")},
    **{k + "_net": Actor(k, horizon="none") for k in KEYS[1:]},
    **{k: Actor("full", horizon=k) for k in ("rank", "family")},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
    "search": Actor("full", horizon="long"),
}
PAIRS = [
    ("full", k)
    for k in (
        "binary",
        "shared",
        "practice",
        "base",
        "off",
        "search",
        "full_net",
        "rank",
        "family",
    )
] + [
    ("boost", "full"),
    ("practice", "shared"),
    ("practice_net", "shared_net"),
    ("full_net", "practice_net"),
    ("full_net", "shared_net"),
    ("rank", "full_net"),
    ("family", "full_net"),
    ("rank", "family"),
]


def home(k):
    return {"binary": Path("runs/g87/binary"), "shared": Path("runs/g91/shared")}.get(
        k, BASE / k
    )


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
    if k == "search":
        cmd[2] = Path("runs/g88/zero/combat.e2ew")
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
                "g92_play.py",
                "g92_eval.py",
                "g92_mix.py",
                "g91_eval.py",
                "g91_mix.py",
                "g90_mix.py",
                "g74_mix.py",
                "g67_eval.py",
                "g57_uid.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH92_PLAN.md",
            )
        },
    }
