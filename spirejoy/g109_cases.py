"""Evaluation only. Try every legal action on the first observed play opportunity after a pick."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g100_bank as sim
import g108_eval
import g108_play
import g109_eval
import g109_play
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g53_screen import execute
from g56_policy import offset
from g65_panel import paired
from g91_receipts import prob
from g109_bank import BASE
from v8_collect import digest
from v9_data import decode

LIMIT = 20
PANEL = Path("results/graph15.json")


def sample(games):
    """Pre-existing community diagnostic list. Limit offers in seed order before watching combat."""
    names = json.loads(PANEL.read_text())["community"]
    keys = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    jobs = []
    for h in HEROES:
        by_card = defaultdict(list)
        for r in games[h]:
            picked = {}
            for _, _, opts, a, j in r["picks"]:
                kind, num = opts[a]
                if kind == 17 and keys.get(num) in names[h]:
                    picked.setdefault(num, j)
            keep = {}
            for num, j in picked.items():
                seen = by_card[num]
                if len(seen) < LIMIT:
                    keep[num] = (keys[num], j)
                    seen.append(r["opening"])
            if keep:
                jobs.append((r, keep))
    return jobs


def recover(job, settings):
    r, keep = job
    h, s = r["hero"], r["opening"]
    c, e = settings("full", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    with TemporaryDirectory(dir=BASE) as td:
        p = Path(td) / "steps"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if (
            g["picks"] != r["picks"]
            or g["won"] != r["won"]
            or g["floor"] != r["floor"]
            or g["restart62"]
            or g["retry"]
            or g["practice"]
        ):
            raise ValueError("unmatched natural trajectory")
        probes = {j: (a, turn, vals) for j, _, turn, _, a, vals, _, _ in g["probes51"]}
        rows = []
        todo = keep.copy()
        for x in decode(p):
            if x["dtype"] != 1 or x["n_classes"] < 2:
                continue
            j = x["index"]
            ids = x["cat"][x["cls_tok"], 17]
            for num, (key, at) in list(todo.items()):
                hit = (ids == num) & np.isin(x["cls_kind"], (1, 2))
                if j <= at or not hit.any():
                    continue
                a, turn, vals = probes[j]
                z = x["logits"]
                rows.append(
                    (
                        h,
                        s,
                        a,
                        turn,
                        key,
                        g["trace54"][:j],
                        hit,
                        z,
                        z - offset(vals),
                        x["a"],
                    )
                )
                del todo[num]
            if not todo:
                break
        return rows


def effect(hit, z, y):
    """Condition only the first action. Preserve the relative distribution over targets."""
    if hit.all() or not hit.any():
        raise ValueError("no alternative")

    def dist(which):
        v = np.zeros(len(which))
        v[which] = prob(z[which])
        return v

    return (dist(hit) - dist(~hit)) @ y


def evaluate(task):
    h, s, a, t, key, cut, hit, z, raw, chosen = task
    j = (key, h, s, a, 1, cut)
    path = sim.path(j)
    sha = sim.collect(j)
    if digest(path) != sha:
        raise ValueError("file drift")
    with np.load(path, allow_pickle=False) as data:
        if np.max(abs(data["logits"] - z)) > 5e-4:
            raise ValueError("score changed on rewind")
        y = data["returns"]
        if y.shape != (sim.REPS, len(z), 7):
            raise ValueError("lost menu")
    r = {
        "hero": h,
        "seed": s,
        "act": a,
        "turn": t,
        "index": len(cut),
        "name": key,
        "actions": len(z),
        "raw": float(prob(raw)[hit].sum()),
        "assisted": float(prob(z)[hit].sum()),
        "used": bool(hit[chosen]),
        "cap": not y[:, :, 6].all(),
        "only": bool(hit.all()),
    }
    if not r["cap"] and not r["only"]:
        r["play_minus_defer"] = effect(hit, z, y[:, :, :6].mean(0)).tolist()
        r["search_minus_raw"] = ((prob(z) - prob(raw)) @ y[:, :, :6].mean(0)).tolist()
    return r


def aggregate(runs, counts):
    out = {}
    for k, count in counts.items():
        group = [r for r in runs if r["name"] == k]
        eligible = [r for r in group if "play_minus_defer" in r]
        out[k] = {
            "sample": count,
            "menus": len(group),
            "eligible": len(eligible),
            "actions": sum(r["actions"] for r in group),
            "played": sum(r["used"] for r in group),
        }
        if group:
            out[k].update(
                {
                    key: float(np.mean([r[key] for r in group]))
                    for key in ("raw", "assisted")
                }
            )
        if eligible:
            for metric in ("play_minus_defer", "search_minus_raw"):
                vals = np.array([r[metric] for r in eligible])
                out[k][metric] = {
                    k2: paired(v) for k2, v in zip(sim.FIELDS[:-1], vals.T, strict=True)
                }
    return out


def run(version, n):
    evaluator, play = {"108": (g108_eval, g108_play), "109": (g109_eval, g109_play)}[
        version
    ]
    jobs = sample(evaluator.read("full"))
    counts = defaultdict(int)
    for _, items in jobs:
        for key, _ in items.values():
            counts[key] += 1
    with (
        TemporaryDirectory(dir=BASE) as td,
        ThreadPoolExecutor(n) as pool,
        patch.multiple(
            sim,
            FOLDER=Path(td),
            path=lambda j: Path(td) / f"{j[1]}-{j[2]}-{j[0]}.npz",
            settings=lambda _, *args: play.settings("full", *args),
        ),
    ):
        menus = [
            v
            for group in pool.map(lambda x: recover(x, play.settings), jobs)
            for v in group
        ]
        print(len(jobs), len(menus), flush=True)
        runs = list(pool.map(evaluate, menus))
    if len({(r["hero"], r["seed"], r["name"]) for r in runs}) != len(runs):
        raise ValueError("repeated root")
    report = {
        "menus": runs,
        "summary": aggregate(runs, counts),
        "actor": play.stamp("full"),
        "files": {
            str(p): digest(Path(p))
            for p in [
                Path(__file__).name,
                PANEL,
                "g100_bank.py",
                evaluator.file("full"),
            ]
        },
        "reps": sim.REPS,
    }
    Path(f"results/graph109-case{version}.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
