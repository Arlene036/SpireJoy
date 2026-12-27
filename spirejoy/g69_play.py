"""Scratch 69 inference. Temperature is conditional on choosing any reward card."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g68_play import configured as parent
from g69_mix import BIN
from v8_collect import digest

BASE = Path("runs/g69")
PRE = 64
STEPS = 112
KEYS = ("full", "win", "bare", "free", "coupled")
TEST = [s + i for s in (179100000, 179300000, 179500000, 179700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="split" if k != "coupled" else "old") for k in KEYS},
    "base": Actor("base", horizon="split"),
    "off": Actor("full", graph=0, horizon="split"),
    "warm": Actor("full", horizon="warm"),
}


def folder(cfg):
    if cfg.arm == "base":
        return Path("runs/g66/full/step64")
    return BASE / cfg.arm / f"step{STEPS}"


def configured(f, h, s, stream, horizon, mode, graph=True, audit=False):
    if horizon not in ("old", "warm", "split") or mode != "unit":
        raise ValueError("invalid sampler")
    cmd, env = parent(f, h, s, stream, "robust", "unit", graph, audit)
    cmd[0] = BIN
    if horizon != "old":
        env["SPIRE_CARD_TEMP69"] = "0.35" if horizon == "split" else "1"
    return cmd, env


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    return configured(
        folder(cfg), h, s, STREAM, cfg.horizon, cfg.mode, cfg.graph, audit
    )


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
                "g69_play.py",
                "g69_eval.py",
                "g69_mix.py",
                "g68_pilot.py",
                "g67_eval.py",
                "g57_uid.py",
                "GRAPH69_PLAN.md",
            )
        },
    }
