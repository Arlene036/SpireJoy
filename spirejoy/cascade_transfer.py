"""Cross the first choice with two continuations on archived evaluation states."""

import argparse
import json
from collections import Counter

import numpy as np

from cascade_probe import policies
from cascade_reward import Cascade
from cascade_trial import ROOT, actors
from replica_probe import BLOCKS, checked_predictions, group
from v9_collect import ACTOR, PARENT, ROLES, collect, digest, read, weights

LABELS = {"win": "binary", "cascade": "rules"}


def plan():
    path, _ = group(0)
    slots = {}
    for k in ROLES:
        for s in BLOCKS[0]:
            slots[k, s] = {
                x["fork"][1]: x["fork"][0] for x in read(path / f"{k}-{s}.gz")[1:]
            }
    used = set()
    roots = {}
    for act in [3, 2, 1]:
        eligible = [
            s
            for s in BLOCKS[0]
            if s not in used and all(act in slots[k, s] for k in ROLES)
        ]
        if len(eligible) < 2:
            raise ValueError("insufficient shared screens")
        for s in eligible[:2]:
            for k in ROLES:
                roots[f"{k}-{s}"] = slots[k, s][act]
            used.add(s)
    return roots


def gather(jobs):
    roots = plan()
    for tag in LABELS:
        collect(
            ROOT / ("transfer-" + tag),
            weights(PARENT),
            BLOCKS[0],
            "sweep",
            jobs,
            roots=roots,
            sparse=True,
            after=actors(tag),
        )


def inspect():
    path, _ = group(0)
    _, answers = checked_predictions(0, policies(), answer_root=ROOT)
    roots = plan()
    files = {}
    for tag in LABELS:
        folder = ROOT / ("transfer-" + tag)
        expect = [
            "sweep",
            digest(ACTOR),
            *map(digest, weights(PARENT)),
            *map(digest, actors(tag)),
            list(BLOCKS[0]),
        ]
        if (
            json.loads((folder / "config.json").read_text()) != expect
            or json.loads((folder / "roots.json").read_text()) != roots
            or {p.stem for p in folder.glob("*.gz")} != set(roots)
        ):
            raise ValueError("mismatched transfer plan")
        files[tag] = folder
    report = {role: Counter() for role in ROLES}
    for key, i in roots.items():
        k = key.split("-")[0]
        rule = Cascade(k)
        parent = read(path / (key + ".gz"))[0]
        act, _, opts, _, _ = next(m for m in parent["picks"] if m[-1] == i)
        n = len(opts)
        order = [[i, act, 0, a, n] for a in range(n)]
        payoffs = {}
        scores = {a: answers[name][f"{key}-{i}"] for a, name in LABELS.items()}
        for tag, folder in files.items():
            ref, *runs = read(folder / (key + ".gz"))
            if (
                ref != parent
                or [g["fork"] for g in runs] != order
                or len(scores[tag]) != n
            ):
                raise ValueError("unmatched states or actions")
            payoffs[tag] = np.array(
                [[int(g["won"]), rule.base.target(g), rule.target(g)] for g in runs]
            )
        report[k].update(compare(scores, payoffs))
    return report


def compare(scores, payoffs):
    chosen = {a: int(np.argmax(z)) for a, z in scores.items()}
    w, c = payoffs["win"], payoffs["cascade"]
    if (
        w.shape != c.shape
        or w.ndim != 2
        or w.shape[1] != 3
        or not np.isfinite([w, c]).all()
    ):
        raise ValueError("inconsistent observed outcomes")
    count = Counter(
        menus=1,
        options=len(w),
        different_choice=int(len(set(chosen.values())) > 1),
        gained=int(np.sum(w[:, 0] < c[:, 0])),
        lost=int(np.sum(w[:, 0] > c[:, 0])),
        double_win=int(np.sum(w[:, 0] * c[:, 0])),
    )
    for actor, vals in payoffs.items():
        count[actor + "_wins"] += int(vals[:, 0].sum())
        count[actor + "_quality_sum"] += float(vals[:, 2].sum())
        for choice, a in chosen.items():
            key = choice + "_then_" + actor
            count[key + "_wins"] += int(vals[a, 0])
            count[key + "_pulse"] += float(vals[a, 1])
    for a in range(len(w)):
        for b in range(a):
            if min(w[a, 0], w[b, 0], c[a, 0], c[b, 0]) == 1:
                d = (w[a, 2] - w[b, 2]) * (c[a, 2] - c[b, 2])
                count.update(comparable=int(d != 0), flipped=int(d < 0))
    return count


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    gather(cli.parse_args().jobs)
    (ROOT / "transfer.json").write_text(
        json.dumps(inspect(), indent=2, allow_nan=False)
    )
