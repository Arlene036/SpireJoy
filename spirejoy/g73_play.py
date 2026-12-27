"""Scratch 73 inference. Temperature is conditional on choosing any reward card."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g70_pilot import configured as parent
from v8_collect import digest

BASE = Path("runs/g73")
PRE = 64
STEPS = 96
KEYS = ("full", "mean", "all", "future", "win", "bare")
TEST = [s + i for s in (187100000, 187300000, 187500000, 187700000) for i in range(250)]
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
        return Path("runs/g72/full/step96")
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
                "g73_play.py",
                "g69_play.py",
                "g70_pilot.py",
                "g70_mix.py",
                "g73_eval.py",
                "g69_mix.py",
                "g68_pilot.py",
                "g67_eval.py",
                "g57_uid.py",
                "GRAPH73_PLAN.md",
            )
        },
    }


def schedule():
    from g72_schedule import schedule as parent_schedule

    plan = parent_schedule()
    held = (
        set(TEST) | set(range(186700000, 186700128)) | set(range(186900000, 186900006))
    )
    if any(s in held for batch in plan for _, s, *_ in batch):
        raise ValueError("training overlap")
    return plan
