"""Same-policy duplicate interventions and paired battle practice."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g92_mix import configure as original
from g97_play import BASE as PRIOR
from g97_play import CONTROLS
from g98_runner import BIN
from v8_collect import digest

BASE = Path("runs/g98")
TEST = [s + i for s in (239100000, 239300000, 239500000, 239700000) for i in range(250)]
NEW = ("terminal", "fixed", "early", "full")
PRACTICE = {"early": 1, "full": 2}
KEYS = ("binary", "practice", "bridge", *NEW)
ARMS = {
    **{k: Actor(k, horizon="long") for k in KEYS},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
    "full_net": Actor("full", horizon="none"),
    "fixed_net": Actor("fixed", horizon="none"),
    "patched": Actor("terminal", horizon="long"),
    "revert": Actor("fixed", horizon="long"),
}
PAIRS = [
    ("full", "early"),
    ("full", "fixed"),
    ("early", "fixed"),
    ("fixed", "terminal"),
    ("fixed", "patched"),
    ("patched", "terminal"),
    ("fixed", "revert"),
    ("terminal", "bridge"),
    ("full", "bridge"),
    ("full", "binary"),
    ("full", "off"),
    ("boost", "full"),
    ("full", "full_net"),
    ("full_net", "fixed_net"),
    ("full", "practice"),
]
NAV = {k: ("terminal", "9,15") for k in NEW} | {"bridge": ("bridge", "9,15")}


def corrected(k):
    return k in (
        "fixed",
        "early",
        "full",
        "patched",
        "off",
        "boost",
        "full_net",
        "fixed_net",
    )


def home(k):
    if k in NEW:
        return BASE / k
    if k == "bridge":
        return PRIOR / "full"
    return CONTROLS[k]


def folder(cfg):
    return home(cfg.arm) / ("step152" if cfg.arm in NAV else "step128")


def navdir(k):
    return PRIOR / ("nav_" + NAV[k][0])


def route(e, k):
    name = ARMS[k].arm
    if name in NAV:
        e.update(
            SPIRE_KIND53=NAV[name][1], SPIRE_NAV53=str(navdir(name) / "build.e2ew")
        )
    e["SPIRE_COPIES98"] = str(int(corrected(k)))


def configure(c, e, mode):
    original(c, e, mode)
    c[0] = BIN


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, k)
    if a.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    return c, e


def stamp(k):
    a = ARMS[k]
    c, e = settings(k, "Silent", 0)
    files = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        files.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": a._asdict(),
        "source": digest(folder(a) / "scratch.pt"),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {str(p): digest(Path(p)) for p in files},
        "code": {
            s: digest(Path(s))
            for s in (
                "g98_play.py",
                "g98_eval.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g98_runner.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH98_PLAN.md",
            )
        },
    }
