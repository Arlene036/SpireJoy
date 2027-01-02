"""Evaluate the first legal use after natural acquisition. Never in the trainer."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g129_startup as probe
import g137_play as play
from g26_eval import encode
from g65_panel import paired
from v8_collect import digest

KEYS = ("guard", "immediate", "span", "rawone", "tandem")


def one(job):
    k, row = job
    actor = SimpleNamespace(
        settings=lambda _, *args: play.settings(k, *args),
        path=lambda _, *args: play.path(k, *args),
    )
    with patch.object(probe, "play", actor), patch.object(probe.data, "BIN", play.BIN):
        return probe.one(row)


def measure(k, workers):
    natural = [r for r in play.read(k)["Silent"] if probe.CARD in r["usage"]]
    with ProcessPoolExecutor(workers) as pool:
        items = [r for r in pool.map(one, [(k, r) for r in natural]) if r is not None]
    source = play.BASE / f"{k}-opportunity.json"
    stats = json.loads(source.read_text())["data"][probe.CARD]
    if len(natural) != stats["picked"] or len(items) != stats["legal"]:
        raise ValueError("not the full sample")
    deltas = (
        {
            field: paired([v[field][0] - v[field][1] for v in items])
            for field in ("cleared", "battle_score", "marked_auto", "later_discard")
        }
        if items
        else {}
    )
    result = {
        "actor": play.stamp(k),
        "records": digest(play.file(k)),
        "items": items,
        "differences": deltas,
    }
    (play.BASE / f"{k}-probe.json").write_text(encode(result))
    print(k, len(items), deltas)


def report():
    paths = (
        "g137_startup.py",
        "g129_startup.py",
        "g128_data.py",
        "g137_play.py",
        "g55_bank.py",
        "g56_policy.py",
        "joyrm/settled30.py",
        "v9_data.py",
        "g65_panel.py",
        play.BIN,
    )
    data = {
        "source": {str(p): digest(Path(p)) for p in paths},
        "repetitions": probe.REPEATS,
    }
    for k in KEYS:
        r = json.loads((play.BASE / f"{k}-probe.json").read_text())
        if r["actor"] != play.stamp(k) or r["records"] != digest(play.file(k)):
            raise ValueError("actor mismatch")
        data[k] = r
    Path("results/graph137-startup.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    for k in sys.argv[2:] or [*KEYS, "report"]:
        if k == "report":
            report()
        elif k in KEYS:
            measure(k, int(sys.argv[1]))
        else:
            raise ValueError(k)
