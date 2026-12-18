"""Offline boundary between JoyRM and the actor. Only scalar terminal returns cross it."""

import json
from pathlib import Path

import chord_extend as repeat
import junction_collect as first
from axis_rollout import OPENINGS
from joyrm import MODEL, RewardModel
from judge_trial import ROOT
from junction_data import FIT, load, write
from relay_cache import paths
from v9_collect import ROLES, digest, read

OUTPUT = ROOT / "rewards.json"


def identity():
    return {
        p.as_posix(): digest(p)
        for p in [
            MODEL,
            Path("joyrm/__init__.py"),
            Path("v9_score.py"),
            Path("judge_catalog.py"),
            FIT,
            repeat.NEW,
            Path("judge_score.py"),
        ]
    }


def recompute():
    stamp = identity()
    rm = RewardModel()
    games = {}
    for r in ROLES:
        for s in OPENINGS:
            path = paths("binary", r, s)[0][0]
            (g,) = read(path)
            games[path.stem] = [digest(path), rm(g)]
    print("natural", len(games), flush=True)
    data = load()
    extras = repeat.more(data)
    rows = {}
    total = 0
    for m in data:
        key = m["key"]
        table = []
        sources = [(first.OUT, first.TRAIN_REPS, 0)]
        if key in extras:
            sources.append((repeat.OUT, repeat.EXTRA, first.TRIALS))
        for folder, count, offset in sources:
            _, *runs = read(folder / (key + ".gz"))
            for i in range(count):
                line = []
                for j in range(m["n"]):
                    g = runs[i * m["n"] + j]
                    if g["fork"] != [m["idx"], m["act"], i + offset, j, m["n"]]:
                        raise ValueError("incorrect arm")
                    if (
                        g["won"]
                        != (m["outcomes"] + extras.get(key, []))[len(table)][j][0]
                    ):
                        raise ValueError("wrong outcome")
                    line.append(rm(g))
                    total += 1
                table.append(line)
        rows[key] = table
        if len(rows) % 12 == 0:
            print("menus", len(rows), "scored", total, flush=True)
    if total != 1152 or len(games) != 256 or stamp != identity():
        raise ValueError("incomplete run")
    write(OUTPUT, {"sources": stamp, "natural": games, "forks": rows})


def scores():
    d = json.loads(OUTPUT.read_text())
    if d["sources"] != identity() or set(d["natural"]) != {
        f"{r}-{s}" for r in ROLES for s in OPENINGS
    }:
        raise ValueError("stale reward model")
    return d


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    recompute()
