"""Reconstruct verified conditional trajectories after intervention. Never train the forced action."""

import argparse
import json
from pathlib import Path

import numpy as np

import canopy_collect as exp
import junction_collect as first
from flux_observe import original
from joyrm.reuse import ReuseRewardModel
from junction_data import write
from loom_cache import encode, sample
from prism_cache import stream
from prism_forks import audit_trajectory
from recur_score import identity
from relay_cache import model_for, paths, wait_for
from v9_collect import ROLES, digest, read
from v9_data import decode

CACHE = exp.ROOT / "cache"
FIT = exp.ROOT / "train.json"
HOLD = exp.ROOT / "held.json"


def suffix_indices(rows, games, s, hero):
    """Stratify the stochastic suffix only. The forced action has no row."""
    selected = sample(rows, games, s, hero)
    i, j, k, t = selected
    starts = np.asarray([g["start"] for g in games])
    ends = np.asarray([g["end"] for g in games])
    if (
        not len(i)
        or np.any(np.diff(i) <= 0)
        or np.any((i < starts[j.astype(int)]) | (i >= ends[j.astype(int)]))
    ):
        raise ValueError("outside sampled suffix")
    return i.astype(int), j.astype(int), k.astype(int), t.astype(np.float32)


def score_group(games, model):
    return [[int(g["won"]), model(g)] for g in games]


def audit(key, idx, model, judge, timeout):
    role, opening = key.split("-")
    s = int(opening)
    path = exp.OUT / (key + ".gz")
    wait_for(path, timeout)
    logs, block = paths("binary", role, s)
    natural, *games = read(path)
    (parent,) = read(logs[0])
    if original(natural) != parent:
        raise ValueError("different sampling parent")
    for p in logs[1:]:
        with (exp.OUT / p.name).open("rb") as f:
            if f.read(p.stat().st_size) != p.read_bytes():
                raise ValueError("different input or policy")
    ((act, _, options, action, _),) = [p for p in parent["picks"] if p[-1] == idx]
    width = len(options)
    if width != 4 or len(games) != first.TRIALS * width:
        raise ValueError("incomplete continuation")
    with np.load(block, allow_pickle=False) as d:
        (slot,) = np.flatnonzero(d["idx"] == idx)
        size = len(d["idx"])
        if (d["route"][slot], d["temp"][slot], d["action"][slot], d["n"][slot]) != (
            0,
            2.5,
            action,
            width,
        ):
            raise ValueError("invalid natural menu")
    rows = list(decode(path.with_suffix(".bin")))
    hidden = np.memmap(
        path.with_suffix(".bin.h"),
        mode="r",
        dtype=[("tower", "<u4"), ("h", "<f4", 256)],
    )
    rng = s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    flows = stream(rng ^ 0x41ED7AC5)
    it = iter(rows)
    audit_trajectory(parent, it, rng)
    end = parent["end"]
    for rep in range(first.TRIALS):
        state = next(flows)
        for a in range(width):
            g = games[width * rep + a]
            if g["fork"] != [idx, act, rep, a, width] or g["start"] != end:
                raise ValueError("inconsistent fork")
            audit_trajectory(g, it, state)
            end = g["end"]
    if len(rows) != len(hidden) or len(rows) != end or next(it, None) is not None:
        raise ValueError("incomplete tensor archive")
    split = width * first.TRAIN_REPS
    train = games[:split]
    i, j, k, t = suffix_indices(rows, train, s, ROLES.index(role))
    if not np.array_equal(hidden["tower"][i], k == 2):
        raise ValueError("different tower")
    dest = CACHE / (key + ".npz")
    stamp = [digest(Path(__file__)), digest(path), digest(block), digest(exp.PLAN)]
    if dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            if data["stamp"].tolist() != stamp or not np.array_equal(i, data["idx"]):
                raise ValueError("stale cache")
    else:
        temp = dest.with_suffix(".tmp.npz")
        np.savez(
            temp,
            stamp=stamp,
            idx=i,
            game=j,
            route=k,
            temp=t,
            state=hidden["h"][i],
            logit=np.concatenate([rows[a]["logits"] for a in i]),
            action=np.array([rows[a]["a"] for a in i]),
            **encode(model, rows, i),
        )
        temp.replace(dest)
    meta = {
        "key": key,
        "idx": idx,
        "index": int(slot),
        "size": size,
        "n": width,
        "act": act,
        "factual": digest(logs[0]),
        "block": stamp[2],
        "cache": digest(dest),
        "games": stamp[1],
        "decisions": len(i),
    }
    return [
        {**meta, "payoffs": score_group(group, judge)}
        for group in (train, games[split:])
    ]


def stamps():
    return {
        "scorer": {str(k): v for k, v in identity().items()},
        "program": digest(first.PROGRAM),
        "collector": digest(exp.PLAN),
        "audit": digest(Path(__file__)),
        "encoding": digest(Path("loom_cache.py")),
    }


def load(held=False):
    data = json.loads((HOLD if held else FIT).read_text())
    root = exp.validate()
    if data["source"] != stamps() or [
        (m["key"], m["idx"]) for m in data["menus"]
    ] != list(root.items()):
        raise ValueError("changed inputs")
    for m in data["menus"]:
        p = np.asarray(m["payoffs"])
        if (
            p.shape != (4 if held else 12, 2)
            or not np.isfinite(p).all()
            or not ((p >= 0) & (p <= 1)).all()
            or not np.array_equal(p[:, 0], p[:, 1] > 0)
        ):
            raise ValueError("bad reward table")
    return data["menus"]


def generate(timeout):
    import torch

    torch.set_num_threads(2)
    CACHE.mkdir(exist_ok=True)
    model = model_for("binary")
    judge = ReuseRewardModel()
    plan = exp.validate()
    before = stamps()
    results = {}
    # Scheduling order only. Serialize in the frozen plan's order.
    for key in sorted(plan, key=lambda x: x.split("-")[::-1]):
        results[key] = audit(key, plan[key], model, judge, timeout)
        print("verified", len(results), key, results[key][0]["decisions"], flush=True)
    if before != stamps():
        raise ValueError("changed contract")
    for j, p in enumerate((FIT, HOLD)):
        write(p, {"source": before, "menus": [results[k][j] for k in plan]})
        load(held=bool(j))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--timeout", type=int, default=0)
    generate(cli.parse_args().timeout)
