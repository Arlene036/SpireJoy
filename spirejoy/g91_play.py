"""Fresh paired openings, crossed network, search, and external graph switches."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g91_mix import configure
from v8_collect import digest

BASE = Path("runs/g91")
PRE, STEPS = 64, 128
TEST = [s + i for s in (223100000, 223300000, 223500000, 223700000) for i in range(250)]
NEW = ("shared", "full")
KEYS = ("binary", "prior", *NEW)
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "base")},
    **{k + "_net": Actor(k, horizon="none") for k in ("prior", "shared", "full")},
    **{k + "_retain": Actor(k, horizon="retain") for k in ("prior", "full")},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
    "search": Actor("full", horizon="long"),
}
PAIRS = [
    ("full", "binary"),
    ("full", "prior"),
    ("shared", "prior"),
    ("full", "shared"),
    ("prior", "binary"),
    ("full", "base"),
    ("full", "off"),
    ("boost", "full"),
    ("full", "search"),
    ("full", "full_net"),
    ("full_net", "prior_net"),
    ("shared_net", "prior_net"),
    ("full_net", "shared_net"),
    ("prior_retain", "prior"),
    ("full_retain", "full"),
    ("full_retain", "prior_retain"),
]


def home(k):
    if k == "prior":
        return Path("runs/g90/long")
    if k == "binary":
        return Path("runs/g87/binary")
    return BASE / k


def folder(cfg):
    if cfg.arm == "base":
        return Path("runs/g86/pre_j/step64")
    return home(cfg.arm) / f"step{STEPS}"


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
    c, e = settings(k, "Silent", 0)
    return {
        "key": k,
        "source": digest(folder(a) / "scratch.pt"),
        "actor": a._asdict(),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {
            str(p): digest(Path(p)) for p in (*c[:3], c[-1], e["SPIRE_RELATION"])
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g91_play.py",
                "g91_eval.py",
                "g91_mix.py",
                "g90_mix.py",
                "g74_mix.py",
                "g67_eval.py",
                "g57_uid.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH91_PLAN.md",
            )
        },
    }
