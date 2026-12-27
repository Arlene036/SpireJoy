"""Scratch 75 inference. Temperature is conditional on choosing any reward card."""

from pathlib import Path

from g26_eval import STREAM
from g64_play import configured as warm
from g65_play import Actor
from g74_mix import BIN
from g75_pilot import configured as parent
from v8_collect import digest

BASE = Path("runs/g75")
PRE = 64
STEPS = 96
KEYS = ("full", "free", "bare", "win", "standard")
TEST = [s + i for s in (191100000, 191300000, 191500000, 191700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="block") for k in KEYS},
    "base": Actor("base", horizon="block"),
    "boost": Actor("full", graph=4, horizon="block"),
    "off": Actor("full", graph=0, horizon="block"),
    "old": Actor("full", horizon="old"),
    "prior": Actor("prior", horizon="old"),
}


def folder(cfg):
    if cfg.arm == "prior":
        return Path("runs/g74/rank/step96")
    if cfg.arm == "base":
        return BASE / "full/step64"
    return BASE / cfg.arm / f"step{STEPS}"


def configured(f, h, s, stream, horizon, mode, graph=True, audit=False):
    if horizon == "one":
        c, e = warm(f, h, s, stream, horizon, mode, graph, audit)
        e["SPIRE_CARD_TEMP69"] = "1"
    else:
        c, e = parent(f, h, s, stream, horizon, mode, graph, audit)
    c[0] = BIN
    if (f / "gate.e2ew").exists():
        raise ValueError("unexpected secondary head")
    return c, e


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
            str(p): digest(Path(p))
            for p in [
                *c[:3],
                c[-1],
                e["SPIRE_RELATION"],
                *([e["SPIRE_TAKE74"]] if "SPIRE_TAKE74" in e else []),
            ]
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g75_play.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g74_model.py",
                "g69_play.py",
                "g70_pilot.py",
                "g70_mix.py",
                "g75_eval.py",
                "g69_mix.py",
                "g68_pilot.py",
                "g67_eval.py",
                "g57_uid.py",
                "GRAPH75_PLAN.md",
            )
        },
    }


def schedule():
    from g72_schedule import schedule as parent_schedule

    plan = parent_schedule()
    held = (
        set(TEST) | set(range(190700000, 190700128)) | set(range(190900000, 190900006))
    )
    if any(s in held for batch in plan for _, s, *_ in batch):
        raise ValueError("training overlap")
    return plan
