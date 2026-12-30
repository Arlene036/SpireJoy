"""Audit the terminal reward gap for skip versus a uniform card. No actor updates."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g57_context import soft
from g65_panel import paired
from g98_play import home
from v8_collect import digest


def differences(menu):
    labels = np.array(menu["kinds"])
    if sum(labels == 18) != 1 or 17 not in labels or set(labels) - {17, 18}:
        return None
    y = np.asarray(menu["values"]).reshape(-1, len(labels), 6)
    if len(y) not in (1, 4) or not np.isfinite(y).all():
        raise ValueError("missing continuations")
    streams = y[1:] if len(y) > 1 else y
    return streams[:, labels == 18, :2].squeeze(1) - streams[:, labels == 17, :2].mean(
        1
    )


def measure(batches, h, act=None):
    by = defaultdict(list)
    skips = []
    taken = 0
    both = pos = neg = excluded = 0
    for b in batches:
        for m in b["outcomes"]:
            if m["hero"] != h or (act is not None and m["act"] != act):
                continue
            d = differences(m)
            if d is None:
                excluded += 1
                continue
            skips.append(float(soft(np.array(m["scores"]))[m["kinds"].index(18)]))
            taken += int(m["kinds"][m["chosen"]] == 18)
            gap = d.mean(0)
            both += int(abs(gap[0]) > 0)
            pos += int(gap[1] > 1e-5)
            neg += int(gap[1] < -1e-5)
            by[m["opening"]].append(gap)
    if not by:
        return {"openings": 0, "eligible": 0, "excluded": excluded}
    a = np.array([np.mean(v, 0) for v in by.values()])
    return {
        "openings": len(by),
        "eligible": sum(len(v) for v in by.values()),
        "excluded": excluded,
        "mean_skip": float(np.mean(skips)),
        "skipped": taken,
        "different_win": both,
        "higher_joy": pos,
        "lower_joy": neg,
        "delta_w": paired(a[:, 0]),
        "delta_j": paired(a[:, 1]),
        "delta_joint": paired(a.mean(1)),
    }


def study():
    data = {}
    for k in ("joy64", "practice", "fixed", "early", "full"):
        f = home("practice" if k == "joy64" else k) / "train.jsonl"
        batches = list(map(json.loads, f.read_text().splitlines()))
        if k in ("joy64", "practice"):
            batches = batches[:64] if k == "joy64" else batches[64:]
        data[k] = {"log": digest(f), "heroes": {h: measure(batches, h) for h in HEROES}}
        data[k]["acts"] = {
            h: {a: measure(batches, h, a) for a in (1, 2, 3)} for h in HEROES
        }
    return {"source": digest(Path(__file__)), "runs": data}


if __name__ == "__main__":
    Path("results/graph98-skip.json").write_text(encode(study()) + "\n")
