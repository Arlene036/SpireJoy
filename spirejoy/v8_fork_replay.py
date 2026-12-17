"""Frozen-policy tests on identical public reward menus. No training imports this file."""

import gzip
import json
from collections import Counter

import numpy as np
import torch

from effect_rules import load_vocab
from v5_report import CARDS
from v8_fork import TEST, path, weights
from v8_model import N, pack, read_policy

LABELS = ("instinct", "parent", "ppo_only", "fork", "balanced", "extended")
DISCARD_EXAMPLES = {"SURVIVOR", "PREPARED", "ACROBATICS", "CALCULATED_GAMBLE"}


def row(d):
    sec, flags, cats, cont = zip(*d["toks"], strict=True)
    if d["dtype"] != 10:
        raise ValueError("Expected a reward menu")
    return {
        "sec": np.asarray(sec, "u1"),
        "tok_flags": np.asarray(flags, "u1"),
        "cat": np.asarray(cats, "i2"),
        "cont": np.asarray(cont, "<f2"),
        "cls_tok": np.asarray(d["cls_tok"], "u2"),
        "cls_kind": np.asarray(d["cls_kind"], "u1"),
        "pool_tok": np.asarray(d["pool_tok"], "u2"),
        "pool_vid": np.asarray(d["pool_vid"], "u2"),
        "pool_w": np.asarray(d["pool_w"], "<f2"),
        "n_tok": len(sec),
        "n_classes": len(d["cls_tok"]),
        "n_pool": len(d["pool_tok"]),
        "is_combat": False,
        "dtype": d["dtype"],
        "act": d["act"],
    }


def screens(file, game):
    with gzip.open(file) as f:
        for line, (floor, opts, c) in zip(f, game["picks"], strict=True):
            d = json.loads(line)
            r = row(d)
            if d["floor"] != floor or d["cls_kind"] != [a for a, _ in opts]:
                raise ValueError("Unmatched menu")
            for i, (kind, k) in enumerate(opts):
                if kind == 17 and k != r["cat"][r["cls_tok"][i], N.C.XC["X_ID_MAIN"]]:
                    raise ValueError("Card ID mismatch")
            yield dict(r, opts=opts, choice=c)


@torch.no_grad()
def predict(nets, rows):
    rows.sort(key=lambda r: r["n_tok"])
    for i in range(0, len(rows), 24):
        part = rows[i : i + 24]
        b = pack(part)
        for key, net in nets.items():
            logits = net.policy(b)
            for r, c, p in zip(
                part, logits.argmax(1).tolist(), logits.softmax(1).tolist(), strict=True
            ):
                r[key] = c
                r[key + "_p"] = p[: r["n_classes"]]


def replay(role, games, nets):
    v = load_vocab()
    prior = nets["fork"].prior.numpy()
    energy = N.C.PRIOR_COLUMNS.index("ENERGY")
    draw = N.C.PRIOR_COLUMNS.index("DRAW")
    strength = N.C.PRIOR_COLUMNS.index("GAINS_STRENGTH")
    hits = N.C.PRIOR_COLUMNS.index("HITS")
    rows = []
    for s, g in zip(TEST, games, strict=True):
        rows.extend(screens(path("fork", role, s).with_suffix(".screens.gz"), g))
    predict(nets, rows)
    stats = Counter()
    transitions = Counter()
    strata = {}

    def record(key, indices):
        if not indices:
            return
        item = strata.setdefault(key, Counter())
        item["offers"] += 1
        for k in LABELS:
            item[k] += int(r[k] in indices)
            item[k + "_mass"] += sum(r[k + "_p"][i] for i in indices)

    for r in rows:
        stats["menus"] += 1
        stats["mismatches"] += int(r["choice"] != r["fork"])
        if r["choice"] != r["fork"]:
            raise ValueError("Exported policy did not reproduce the simulator action")
        for key in ("parent", "instinct", "ppo_only", "balanced", "extended"):
            stats[key + "_changed"] += int(r[key] != r["fork"])
            stats[key + "_tv_sum"] += 0.5 * sum(
                abs(p - q) for p, q in zip(r[key + "_p"], r["fork_p"], strict=True)
            )
            stats[key + "_to_skip"] += int(
                r[key] != r["fork"] and r["opts"][r["fork"]][0] == 18
            )
            stats[key + "_from_skip"] += int(
                r[key] != r["fork"] and r["opts"][r[key]][0] == 18
            )
        cards = {i: k for i, (kind, k) in enumerate(r["opts"]) if kind == 17}
        names = {i: v[k][1].removesuffix("_CARD") for i, k in cards.items()}
        if r["parent"] != r["fork"]:

            def action(label, r=r, names=names):
                i = r[label]
                kind = r["opts"][i][0]
                return names.get(i, "SKIP" if kind == 18 else f"ACTION_{kind}")

            transitions[r["act"], action("parent"), action("fork")] += 1
        ids = r["cat"][:, N.C.XC["X_ID_MAIN"]]
        relics = {v[k][1] for k in ids[r["sec"] == N.C.SEC["RELIC"]]}
        deck = Counter()
        for j in np.flatnonzero(r["sec"] == N.C.SEC["DECK"]):
            deck[ids[j]] += round(float(r["cont"][j, N.C.SCTX_C["COUNT"]]) * 5)
        total = sum(deck.values())
        if not total:
            raise ValueError("Missing deck")
        disc = sum(
            n
            for k, n in deck.items()
            if v[k][1].removesuffix("_CARD") in DISCARD_EXAMPLES
        )
        draws = sum(n for k, n in deck.items() if prior[k, draw] > 0)
        if cards:
            record(
                f"act_{r['act']}_skip",
                {i for i, (kind, _) in enumerate(r["opts"]) if kind == 18},
            )
        record(
            "energy_draw_" + ("high" if draws / total >= 0.15 else "low"),
            {i for i, k in cards.items() if prior[k, energy] > 0},
        )
        if role == "Silent":
            record(
                "planner_examples_" + ("2plus" if disc >= 2 else "0to1"),
                {i for i, k in names.items() if k == "MASTER_PLANNER"},
            )
            record(
                "poison_skull_" + str(int("SNECKO_SKULL" in relics)),
                {i for i, k in names.items() if k in {"CORROSIVE_WAVE", "ENVENOM"}},
            )
        if role == "Ironclad":
            has_str = any(prior[k, strength] > 0 for k in deck)
            record(
                "multi_strength_" + str(int(has_str)),
                {i for i, k in cards.items() if prior[k, hits] > 0.2 + 1.0e-6},
            )
        for name in CARDS[role]:
            record(name, {i for i, k in names.items() if k == name})
    return {
        "counts": dict(stats),
        "vs_parent_switches": [
            {"act": act, "parent": a, "fork": b, "count": n}
            for (act, a, b), n in sorted(transitions.items())
        ],
        "strata": {k: dict(v) for k, v in sorted(strata.items())},
    }


def networks():
    torch.set_num_threads(3)
    return {k: read_policy(weights(k)[0])[0].eval() for k in LABELS}
