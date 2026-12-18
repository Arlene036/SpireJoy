"""Turn complete simulated episodes into a signed-off table of scalar returns."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import chord_extend as repeat
import junction_collect as first
from axis_rollout import OPENINGS
from joyrm.reuse import ReuseRewardModel
from junction_data import FIT, load, write
from recur_trial import ROOT
from relay_cache import paths
from v9_collect import ROLES, digest, read

OUTPUT = ROOT / "rewards.json"


def identity():
    keys = (
        "joyrm/model.json",
        "joyrm/realized.py",
        "joyrm/evidence.py",
        "joyrm/reuse.py",
        "joyrm/__init__.py",
        "v9_score.py",
        "judge_catalog.py",
        "recur_score.py",
    )
    return {p.as_posix(): digest(p) for p in [*map(Path, keys), FIT, repeat.NEW]}


def training_groups():
    """Yield all legal options for one simulator continuation at a time."""
    data = load()
    extras = repeat.more(data)
    for menu in data:
        key = menu["key"]
        width = menu["n"]
        expected = menu["outcomes"] + extras.get(key, [])
        sources = [(first.OUT, first.TRAIN_REPS, 0)]
        if key in extras:
            sources.append((repeat.OUT, repeat.EXTRA, first.TRIALS))
        index = 0
        for root, n, shift in sources:
            _, *games = read(root / (key + ".gz"))
            for i in range(n):
                group = games[i * width : (i + 1) * width]
                if len(group) != width:
                    raise ValueError("truncated training group")
                for j, g in enumerate(group):
                    if (
                        g["fork"] != [menu["idx"], menu["act"], i + shift, j, width]
                        or g["won"] != expected[index][j][0]
                    ):
                        raise ValueError("wrong simulator trajectory")
                yield key, group
                index += 1
        if index != len(expected):
            raise ValueError("wrong repetition count")


def recompute():
    ROOT.mkdir(parents=True, exist_ok=True)
    before = identity()
    model = ReuseRewardModel()
    counts = defaultdict(Counter)

    def score(g, split):
        s = model.evaluate(g)
        out = counts[split]
        out["total"] += 1
        if g["won"]:
            out["wins"] += 1
            out["potential"] += s["build"] > 0
            out["credited"] += s["realized"] > 0
            out["maximum"] += s["realized"] == 1
            out["J_high"] += s["joy"] >= 0.7
            for k, p in s["profiles"].items():
                out["eligible_" + k] += p["score"] > 0
            for k in {p["family"] for p in s["matches"] if p["credit"]}:
                out["witnessed_" + k] += 1
        return s["reward"]

    natural = {}
    for r in ROLES:
        for opening in OPENINGS:
            p = paths("binary", r, opening)[0][0]
            (g,) = read(p)
            natural[p.stem] = [digest(p), score(g, "natural")]
    print("natural", len(natural), flush=True)
    groups = defaultdict(list)
    for i, (key, games) in enumerate(training_groups(), 1):
        groups[key].append([score(g, "forks") for g in games])
        if i % 48 == 0:
            print("complete groups", i, flush=True)
    if (
        before != identity()
        or len(natural) != 256
        or len(groups) != 72
        or counts["forks"]["total"] != 1152
    ):
        raise ValueError("missing training rows or inputs changed")
    write(ROOT / "fit_coverage.json", counts)
    write(OUTPUT, {"sources": before, "natural": natural, "forks": groups})


def scores():
    data = json.loads(OUTPUT.read_text())
    if data["sources"] != identity() or set(data["natural"]) != {
        f"{r}-{s}" for r in ROLES for s in OPENINGS
    }:
        raise ValueError("stale terminal score table")
    return data


if __name__ == "__main__":
    recompute()
