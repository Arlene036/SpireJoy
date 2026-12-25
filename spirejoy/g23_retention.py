"""Do changes survive removing the graph? Compare common starting conflicts.

The graph's proposed replacement is a reference, never a ground truth.
A training-menu check compares the sign of the root target for that
particular pair against the frozen parent's actual greedy continuation.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g21_collect import BASE, ROLES, ROOT, TRAIN, digest, read, write
from g21_collect import OUT as PREV
from g22_counter import choices
from g22_data import validate as verify
from g22_reward import scores
from g23_batches import blocks
from g23_cross import inputs_for_audit
from g23_data import RESULT, validate
from g23_sample import OUT


def retention(rows):
    out = Counter()
    for v in rows:
        ix = {k: int(np.argmax(a)) for k, a in v.items()}
        i, j = ix["soft"], ix["softOff"]
        out["menus"] += 1
        if i == j:
            continue
        out["parent_switch"] += 1
        for k in ("off", "winOff", "jointOff", "guide", "win", "joint"):
            label = "graph" if ix[k] == i else "base" if ix[k] == j else "other"
            out[k + "_" + label] += 1
        out["guide_only"] += int(ix["off"] == i and ix["winOff"] != i)
        out["win_only"] += int(ix["off"] != i and ix["winOff"] == i)
        out["shared"] += int(ix["off"] == i and ix["winOff"] == i)
    return out


def compare(v, i, j):
    # Sign of the exact two-block mean before positive reliability weighting.
    # Last column is the frozen parent's greedy result, with no policy sampling.
    result = {}
    for k, curve in v.items():
        a, b = curve[:, i], curve[:, j]
        d = a.mean() - b.mean()
        result[k] = "on" if d > 0 else "off" if d < 0 else "tie"
    return result


def validate_fixed():
    table = dict(np.load(OUT / "fixed.npz"))
    page = (OUT / "menus.html").read_text()
    rows = json.JSONDecoder().raw_decode(page.split("const rows=", 1)[1])[0]
    if len(rows) != 941 or any(
        not np.array_equal([a["actors"][k] for a in rows], v) for k, v in table.items()
    ):
        raise ValueError("stale menus")
    return rows


def training(hero, src, targets, weight):
    out = Counter()
    for seed in TRAIN:
        tag = f"{hero}-{seed}"
        g = read(PREV / "start" / (tag + ".gz"))[0]
        probes = src["greedy"][tag]
        found = 0
        for p, q in zip(g["picks"], g["kg"], strict=True):
            index, _, _, raw, x, z = q
            key = str(index)
            if key not in probes:
                continue
            found += 1
            out["menus"] += 1
            pick = choices(p[2], raw, x, z, targets, weight)
            i, j = pick["on"], pick["off"]
            if i == j:
                continue
            out["parent_switch"] += 1
            ref = src["ref"][hero]
            split = blocks(
                *(scores(src[k][k + "/" + tag][key], ref) for k in ("build", "combat"))
            )
            d = scores(src["joint"][tag][key], ref)[:4]
            joint = blocks(d[:2], d[2:])
            greedy = scores(probes[key], ref)[None]
            v = {
                "guide": split[:, :, 2],
                "win": split[:, :, 0],
                "joint": joint[:, :, 2],
                "greedy_rank": greedy[:, :, 2],
                "greedy_win": greedy[:, :, 0],
            }
            labels = compare(v, i, j)
            for k, value in labels.items():
                out[k + "_" + value] += 1
            out["guide_" + labels["guide"] + "_win_" + labels["win"]] += 1
            for k in ("win", "guide", "joint"):
                out[k + "_" + labels[k] + "_deployment_" + labels["greedy_rank"]] += 1
        if found != 2:
            raise ValueError("panel")
    return out


def main():
    validate()
    verify()
    rows = validate_fixed()
    src = inputs_for_audit()
    w = json.loads((ROOT / BASE / "relation.json").read_text())["lambda"]
    out = {
        "archive": digest(RESULT),
        "probe": digest(Path("results/graph23-probe.json")),
    }
    for h, hero in enumerate(ROLES):
        fixed = [r for r in rows if r["hero"] == h]
        if {r["seed"] for r in fixed} & set(TRAIN):
            raise ValueError("same starts")
        out[hero] = {
            "openings": len({r["seed"] for r in fixed}),
            "fixed": retention(r["actors"] for r in fixed),
            "training": training(hero, src, graph()["targets"], w),
        }
    write(Path("results/graph23-retention.json"), out)


if __name__ == "__main__":
    main()
