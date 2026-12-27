"""Scratch 72 inference. Temperature is conditional on choosing any reward card."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g70_pilot import configured as parent
from v8_collect import digest

BASE = Path("runs/g72")
PRE = 64
STEPS = 96
KEYS = ("full", "free", "gate", "rank", "spread", "win", "bare", "bridge")
TEST = [s + i for s in (185100000, 185300000, 185500000, 185700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="split") for k in KEYS},
    "base": Actor("base", horizon="split"),
    "boost": Actor("full", graph=4, horizon="split"),
    "off": Actor("full", graph=0, horizon="split"),
    "block": Actor("full", horizon="block"),
    "prior": Actor("prior", horizon="split"),
}


def folder(cfg):
    if cfg.arm == "prior":
        return Path("runs/g71/terminal/step96")
    if cfg.arm == "base":
        return Path("runs/g66/full/step64")
    return BASE / cfg.arm / f"step{STEPS}"


def configured(f, h, s, stream, horizon, mode, graph=True, audit=False):
    if horizon not in ("split", "block") or mode != "unit":
        raise ValueError("invalid sampler")
    return parent(
        f, h, s, stream, "block" if horizon == "block" else "old", mode, graph, audit
    )


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    cmd, env = configured(
        folder(cfg), h, s, STREAM, cfg.horizon, cfg.mode, bool(cfg.graph), audit
    )
    if cfg.graph == 4:
        env["SPIRE_RELATION"] = str(BASE / "boost.json")
    return cmd, env


def stamp(k):
    cfg = ARMS[k]
    c, e = settings(k, "Silent", 0)
    return {
        "key": k,
        "source": digest(folder(cfg) / "scratch.pt"),
        "actor": cfg._asdict(),
        "sampler": {key: value for key, value in e.items() if key.startswith("SPIRE_")},
        "files": {
            str(p): digest(Path(p)) for p in [*c[:3], c[-1], e["SPIRE_RELATION"]]
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g72_play.py",
                "g69_play.py",
                "g70_pilot.py",
                "g70_mix.py",
                "g72_eval.py",
                "g69_mix.py",
                "g68_pilot.py",
                "g67_eval.py",
                "g57_uid.py",
                "GRAPH72_PLAN.md",
            )
        },
    }
