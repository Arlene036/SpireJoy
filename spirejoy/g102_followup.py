"""Post-training diagnostic only. Try all legal moves on natural setup hands."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()


import numpy as np
import torch

import g90_recheck as probe
import g92_followup as previous
import g94_examples as examples
import g101_intervention as reader
from g26_eval import encode
from g29_usage import name, vocab
from g90_opportunities import prob
from g90_recheck import HERO, TARGETS
from g92_followup import aggregate, check
from g97_nav import probabilities
from g102_audit import actor
from g102_eval import file, read
from g102_play import settings, stamp
from v8_collect import digest

original = probe.branch


def store(s, g, f, act, r, hit, path):
    item = original(s, g, f, act, r, hit, path)
    # Preserve the same opening and every action preceding this hand.
    item["menu"] = r
    item["hit"] = hit
    item["job"] = ("held", HERO, s, act, 1, g["trace54"][: r["index"]])
    return item


def crossed(groups, k, n):
    valid = [[r for r in group if not r.get("censored")] for group in groups]
    subjects = [g for g in valid if g]
    all_rows = [r for group in subjects for r in group]
    if not all_rows:
        return {}
    with ThreadPoolExecutor(n) as pool:
        other = list(
            pool.map(reader.replay, [(r["job"], "fixed", 0) for r in all_rows])
        )
    with torch.no_grad():
        raw = {
            a: probabilities(actor(a), [r["menu"] for r in all_rows])
            for a in ("ordinary", "full", "finish")
        }
    for i, r in enumerate(all_rows):
        hist = np.log(raw[k][i].clip(1e-35))
        logged = r["menu"]["logits"] - hist
        if abs(raw[k][i][r["hit"]].sum() - r["raw"]) > 1e-4:
            raise ValueError("unassisted logits drift")
        if np.ptp(logged - other[i]) > 2e-4:
            raise ValueError("different planner for identical public state")
        r["cross"] = {}
        for a, w, b in (
            ("ordinary_net", "ordinary", 0),
            ("ordinary", "ordinary", other[i]),
            ("full_net", "full", 0),
            ("full", "full", other[i]),
            ("finish_net", "finish", 0),
            ("finish", "finish", other[i]),
        ):
            r["cross"][a] = float(
                prob(np.log(raw[w][i].clip(1e-35)) + b)[r["hit"]].sum()
            )
        if abs(r["cross"][k] - r["assisted"]) > 1e-4:
            raise ValueError("assisted logits drift")
    return {
        a: float(np.mean([np.mean([r["cross"][a] for r in g]) for g in subjects]))
        for a in all_rows[0]["cross"]
    }


def main(n):
    torch.set_num_threads(1)
    result = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g92_followup.py")),
        "branch": digest(Path("g90_recheck.py")),
        "fields": [
            "battle_clear",
            "terminal_joy",
            "battle_joy",
            "through",
            "after",
            "win",
        ],
        "actors": {},
    }
    for k in ("full", "ordinary"):
        games = read(k)[HERO]
        tasks = []
        for t in TARGETS:
            ids = [
                i for i, (kind, v) in vocab().items() if kind == "card" and name(v) == t
            ]
            tasks.extend((k, r, t, ids) for r in games if t in r["usage"])

        def binding(_, h, s, audit, arm=k):
            return settings(arm, h, s, audit)

        with (
            patch.object(probe, "branch", store),
            patch.object(previous, "settings", settings),
            patch.object(probe, "settings", binding),
            ThreadPoolExecutor(n) as pool,
        ):
            rows = list(pool.map(check, tasks))
        result["actors"][k] = {
            "actor": stamp(k),
            "data": digest(file(k)),
            "same_hand": {
                t: crossed([g for key, g in rows if key == t], k, n) for t in TARGETS
            },
            "cards": {
                t: aggregate([g for key, g in rows if key == t]) for t in TARGETS
            },
        }
    with patch.multiple(examples, read=read, settings=settings):
        result["examples"] = list(examples.examples())
        result["reader_examples"] = digest(Path("g94_examples.py"))
    Path("results/graph102-followup.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
