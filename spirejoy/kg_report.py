"""Paired inference cells with frozen independent metrics and two references."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

import joy16_eval
import mesh_observe
from effect_rules import load_vocab
from joy16_replay import strip
from joy16_rewards import PACKAGE, TERMS
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from kg_build import CHECKED
from kg_fit import ARMS, START
from kg_run import EVAL, GRAPH, ROLES, ROOT, TRAIN, check, digest, inspect, read, write
from pulse_reward import Pulse
from rise_report import observe

OUT = Path("results/graph1.json")
FINAL = Path("results/graph2.json")
RANKED_FILE = Path("results/graph3.json")
RANK_CELLS = ("plain3", "ranked0", "ranked3")
EXTRA = ("plain2", "strong0", "strong2")
CELLS = ("binary", "joy16", "plain0", "plain1", "guided0", "guided1")
EXAMPLES = ("RUPTURE", "DOMINATE", "CORROSIVE_WAVE", "MASTER_PLANNER")
ROLES_NEEDED = ("loss", "vulnerable", "draw", "discard")


def context(g, v, groups):
    """Post-hoc diagnostics only. No examples are selected for learning."""
    result = defaultdict(Counter)
    for menu, extra in zip(g["picks"], g["kg"], strict=True):
        _, _, offers, a, _ = menu
        _, deck, values, z = extra
        names = [
            v[vid][1].removesuffix("_CARD") if kind == 17 else None
            for kind, vid in offers
        ]
        raw = int(np.argmax(z))
        if len(offers) > 1:
            result["decisions"].update(
                menus=1,
                redirected=raw != a,
                from_skip=raw != a and offers[raw][0] == 18,
                to_skip=raw != a and offers[a][0] == 18,
                between_cards=raw != a and offers[raw][0] == offers[a][0] == 17,
            )
        state = [i.removesuffix("_CARD") for i in deck]
        for needed, source in zip(ROLES_NEEDED, EXAMPLES, strict=True):
            if source not in state:
                continue
            options = {i for i, name in enumerate(names) if name in groups[needed]}
            key = source
            if source == "RUPTURE" and any(i in groups["loss"] for i in state):
                options = {i for i, name in enumerate(names) if name in groups["multi"]}
                key = "loss_to_multi"
            if not options:
                continue
            result[key].update(
                menus=1,
                matched=any(values[i] > 0 for i in options),
                chosen=a in options,
                top_before=raw in options,
            )
    return result


def observe_run(g, role, label, judge, pulse, vocab, groups):
    if label not in CELLS[:2]:
        inspect(g, int(label[-1]), False)
        links = context(g, vocab, groups)
        g.pop("kg")
    else:
        links = {}
    old = label == "binary"
    r = judge.evaluate(g) if not old else {"reward": 0}
    # The cached control lacks event callers. It can be compared on Pulse only.
    core = thin(mesh_observe.strip(g if old else strip(g)))
    high = bool(g["won"] and pulse.target(core) >= pulse.reference["cut"])
    if old:
        from collections import Counter

        offered, taken = Counter(), Counter()
        skip = menus = 0
        for _, _, opts, c, _ in g["picks"]:
            cards = {
                j: vocab[k][1].removesuffix("_CARD")
                for j, (kind, k) in enumerate(opts)
                if kind == 17
            }
            if not cards:
                continue
            menus += 1
            skip += opts[c][0] == 18
            offered.update(set(cards.values()))
            if c in cards:
                taken[cards[c]] += 1
        return {
            "wins": int(g["won"]),
            "high": int(high),
            "skips": skip,
            "menus": menus,
            "taken": taken,
            "offered": offered,
            "size": len(g["deck"]),
            "links": links,
        }

    class Receipt:
        def evaluate(self, _):
            return r

    row = observe(core, Receipt(), pulse, vocab)
    if row["high"] != high:
        raise ValueError("wrong metric")
    row["links"] = links
    if g["won"]:
        q = r["rule16"]
        row.update({u: q[u] for u in ("P", *TERMS)}, J=r["joy"], F=r["friction"])
    return row


def summarize(data, cards):
    wins = [x for x in data if x["wins"]]

    def total(k):
        return sum(r[k] for r in data)

    fields = ["size"]
    if "reward" in data[0]:
        fields += ["P", *TERMS, "F", "J", "closing_gain"]
    out = {
        "runs": len(data),
        "wins": len(wins),
        "high": total("high"),
        "avg": {u: mean(r[u] for r in wins) for u in fields},
        "picks": {
            c: [sum(x[k][c] for x in data) for k in ("taken", "offered")] for c in cards
        },
        "skip": [total("skips"), total("menus")],
    }
    if "reward" in data[0]:
        out.update(
            return_rate=total("reward") / len(data),
            used=[sum(x[k] for x in wins) for k in ("active", "draws")],
        )
    stats = defaultdict(Counter)
    for x in data:
        for k, v in x["links"].items():
            stats[k].update(v)
    out["links"] = stats
    return out


def paired(rows, heroes, stronger=False, ranked=False):
    rng = np.random.default_rng(934)
    n = len(EVAL)
    mid = n // 2
    indices = np.column_stack(
        [
            rng.integers(0, mid, size=(5000, mid)),
            rng.integers(mid, n, size=(5000, n - mid)),
        ]
    )
    totals = {}
    result = {}
    for k in CELLS + (EXTRA if stronger else ()) + (RANK_CELLS if ranked else ()):
        x = sum(
            np.asarray([[r["wins"], r["high"]] for r in rows[k, h]]) for h in heroes
        )
        u = np.vstack([x.sum(0), x[indices].sum(1)])
        totals[k] = np.stack(
            [
                u[:, 0] / (len(heroes) * n),
                u[:, 1] / u[:, 0],
                u[:, 1] / (len(heroes) * n),
            ],
            axis=1,
        )
    targets = (
        ("guided1", "plain0"),
        ("plain1", "plain0"),
        ("guided1", "plain1"),
        ("guided0", "plain0"),
        ("guided1", "guided0"),
        ("guided1", "binary"),
        ("guided1", "joy16"),
    )
    if stronger:
        targets += tuple(
            ("strong2", b)
            for b in ("plain0", "plain2", "guided1", "strong0", "binary", "joy16")
        ) + (("strong0", "plain0"), ("strong0", "guided0"), ("plain2", "plain0"))
    if ranked:
        targets += tuple(
            ("ranked3", b)
            for b in ("plain0", "plain3", "ranked0", "strong2", "binary", "joy16")
        ) + (("ranked0", "plain0"), ("plain3", "plain0"))
    for a, b in targets:
        diff = totals[a] - totals[b]
        result[a + "_" + b] = np.column_stack(
            [diff[0], *np.quantile(diff[1:], [0.025, 0.975], axis=0)]
        ).tolist()
    return result


def report(stronger=False, ranked=False):
    stronger = stronger or ranked
    old = json.loads(Path("results/joy16.json").read_text())
    group = json.loads(GRAPH.read_text())["roles"]
    judge = Joy16RewardModel()
    if digest(PACKAGE) != old["judge"] or set(TRAIN) & set(EVAL):
        raise ValueError("different scorer or overlap")
    v = load_vocab()
    summary = {
        "cells": {},
        "train": {},
        "monitor": json.loads((ROOT / "monitor.json").read_text()),
        "community": {h: old["baseline"][h]["community"] for h in ROLES},
    }
    rows = {}
    for l in ARMS + (("strong",) if stronger else ()) + (("ranked",) if ranked else ()):
        d = json.loads((ROOT / l / "summary.json").read_text())
        if (
            d["start"] != digest(START)
            or d["source"]
            != digest(Path("kg_scale.py" if l not in ARMS else "kg_fit.py"))
            or d["model"] != old["judge"]
        ):
            raise ValueError("different fit")
        summary["train"][l] = d
    for k in CELLS + (EXTRA if stronger else ()) + (RANK_CELLS if ranked else ()):
        source = {
            panel: joy16_eval.check(panel, k)
            if k in CELLS[:2]
            else check(k[:-1], int(k[-1]), False)
            for panel in joy16_eval.PANELS
        }
        summary["cells"][k] = {}
        for role in ROLES:
            data = rows[k, role] = []
            pulse = Pulse(role)
            for s in EVAL:
                (panel,) = [
                    tag for tag, starts in joy16_eval.PANELS.items() if s in starts
                ]
                (g,) = read(source[panel] / f"{role}-{s}.gz")
                data.append(observe_run(g, role, k, judge, pulse, v, group))
            x = summarize(data, summary["community"][role])
            summary["cells"][k][role] = x
            print(k, role, x["wins"], x["high"], x["avg"]["size"], flush=True)
    summary["paired"] = {h: paired(rows, [h], stronger, ranked) for h in ROLES}
    summary["paired"]["all"] = paired(rows, ROLES, stronger, ranked)
    if stronger:
        if (
            summary["train"]["strong"]["monitor"][0]
            != summary["monitor"]["steps"]["plain"][0]
        ):
            raise ValueError("different fixed probes")
        fallbacks = [
            f
            for k in CELLS[2:] + EXTRA
            for f in check(k[:-1], int(k[-1]), False).glob("*.observer.json")
        ]
        if any(json.loads(f.read_text())["sim"] != digest(CHECKED) for f in fallbacks):
            raise ValueError("different recovery observer")
        summary["observer"] = {"sim": digest(CHECKED), "rechecked": len(fallbacks)}
        original = json.loads(OUT.read_text())
        if any(summary["cells"][l] != original["cells"][l] for l in CELLS):
            raise ValueError("candidate results changed")
    if ranked:
        if (
            summary["train"]["ranked"]["monitor"][0]
            != summary["monitor"]["steps"]["plain"][0]
        ):
            raise ValueError("different fixed panel")
        previous = json.loads(FINAL.read_text())
        for key in ("cells", "train"):
            if any(summary[key][name] != v for name, v in previous[key].items()):
                raise ValueError("changed control")
    write(RANKED_FILE if ranked else FINAL if stronger else OUT, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--stronger", action="store_true")
    cli.add_argument("--rank-only", action="store_true")
    a = cli.parse_args()
    report(a.stronger, a.rank_only)
