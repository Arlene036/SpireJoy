"""Compare credit windows separately from test-time search."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import configure
from g98_play import folder as previous
from g98_play import route as routing
from g98_stages import PATHS
from v8_collect import digest

BASE = Path("runs/g100")
TEST = [s + i for s in (245100000, 245300000, 245500000, 245700000) for i in range(250)]
NEW = ("terminal", "soon", "full")
KEYS = ("binary", "practice", "fixed", *NEW)
COLD = {"cold": "fixed", "chill": "full", "short_base": "fixed", "short": "full"}
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "joy64", "win64")},
    **{k: Actor(v, horizon="long") for k, v in COLD.items()},
    **{k + "_net": Actor(k, horizon="none") for k in ("fixed", "full")},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
PAIRS = [
    ("practice", "binary"),
    ("joy64", "win64"),
    ("terminal", "fixed"),
    ("soon", "terminal"),
    ("full", "soon"),
    ("full", "terminal"),
    ("full", "fixed"),
    ("full", "binary"),
    ("cold", "fixed"),
    ("chill", "full"),
    ("chill", "cold"),
    ("short", "chill"),
    ("short_base", "cold"),
    ("short", "short_base"),
    ("full", "off"),
    ("boost", "full"),
    ("full_net", "fixed_net"),
    ("full", "full_net"),
]


def home(k):
    return BASE / k


def folder(a):
    if a.arm in PATHS:
        return PATHS[a.arm]
    return home(a.arm) / "step152" if a.arm in NEW else previous(a)


def route(e, k):
    if k not in PATHS:
        routing(e, "fixed" if k in NEW else k)
    else:
        e["SPIRE_COPIES98"] = "0"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, a.arm)
    if k in COLD:
        e["SPIRE_FAMILIES60"] = "0.30,1,1"
    if k.startswith("short"):
        e["SPIRE_EXTRA54"] = "40"
    if a.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    return c, e


def stamp(k):
    a = ARMS[k]
    c, e = settings(k, "Silent", 0)
    paths = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        paths.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": a._asdict(),
        "source": digest(folder(a) / "scratch.pt"),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {str(p): digest(Path(p)) for p in paths},
        "code": {
            s: digest(Path(s))
            for s in (
                "g100_play.py",
                "g100_eval.py",
                "GRAPH100_PLAN.md",
                "g98_play.py",
                "g98_runner.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g76_play.py",
                "joyrm/settled30.py",
            )
        },
    }
