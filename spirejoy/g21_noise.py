"""Diagnose instability of terminal labels, with no change to policy or scorer.

A four-win block is [A1,A2,B1,B2] for paired continuations 1 and 2.
The three contrasts describe these four observations only. In particular the
interaction includes rollout noise; no causal variance fractions are inferred.
"""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_use import evidence, linked
from g21_collect import OUT, ROLES, digest, read, write
from g21_data import validate
from g21_effects import outcome, strata


def distance(x, y):
    total = (x | y).total()
    return 1 - (x & y).total() / total if total else 0.0


def later(game):
    return Counter(
        v for _, _, offers, j, _ in game["picks"] for k, v in [offers[j]] if k == 17
    )


def block(y, bags):
    a, b, c, d = y
    x1, x2, y1, y2 = bags
    return np.array(
        [
            float((a - c) * (b - d) > 0),
            0.5 * (abs(a - c) + abs(b - d)),
            0.5 * (abs(a - b) + abs(c - d)),
            0.5 * (distance(x1, y1) + distance(x2, y2)),
            0.5 * (distance(x1, x2) + distance(y1, y2)),
            ((a - c) + (b - d)) ** 2 / 4,
            ((a - b) + (c - d)) ** 2 / 4,
            ((a - c) - (b - d)) ** 2 / 4,
        ]
    )


def collect(name, tag, label, catalog):
    path = OUT / name / (tag + ".gz")
    if digest(path) != label["files"][0]:
        raise ValueError("drift")
    g, *lines = read(path)
    pool = {(i, rep, j): q for q in lines for i, _, rep, j, _ in [q["fork"]] if rep}
    blocks = defaultdict(list)
    cards = Counter()
    for (act, _, opts, _, i), (_, held, _, raw, x, _) in zip(
        g["picks"], g["kg"], strict=True
    ):
        if str(i) not in label["roots"]:
            continue
        v = np.array(label["roots"][str(i)])
        both = np.flatnonzero(v[:, :, 0].all(0))
        pair = {j: [pool[i, k, j] for k in [1, 2]] for j in both}
        if any(not t["won"] for rows in pair.values() for t in rows):
            raise ValueError("label mismatch")
        for j, _, offer, _ in strata(act, opts, held, raw, x, catalog):
            if j not in pair:
                continue
            trial = [outcome(t, offer, held, catalog) for t in pair[j]]
            # Test the opportunity funnel even for paid pairs that the graph lacks.
            for t, row in zip(trial, pair[j], strict=True):
                deck = {card for card, _ in row["deck"]}
                links = (
                    linked(deck, offer, catalog["sources"]) if offer in deck else set()
                )
                ledgers = [evidence(b) for b in row["bosses"].values()]
                t["has_link"] = int(bool(links))
                t["co_play"] = int(
                    any(
                        any(set(edge) <= active for edge in links)
                        for active, _, _ in ledgers
                    )
                )
                t["any_paid"] = int(
                    bool(t["retained"])
                    and any(
                        any(offer in edge for edge in paid) for _, _, paid in ledgers
                    )
                )
                if not (
                    t["paid"] <= t["transfer"] <= t["co_play"] <= t["has_link"]
                    and t["paid"] <= t["any_paid"] <= t["played"]
                ):
                    raise ValueError("outcome funnel")
            cards["both_win"] += 1
            for key in (
                "played",
                "new_partner",
                "paid",
                "new_paid",
                "retained",
                "has_link",
                "co_play",
                "transfer",
                "any_paid",
            ):
                n = sum(t[key] for t in trial)
                cards[f"{key}_{n}"] += 1
        for a, b in combinations(both, 2):
            y = v[:, [a, b], 2].T.ravel()
            if y[0] == y[2] or y[1] == y[3]:
                continue
            entry = block(y, [later(t) for t in pair[a] + pair[b]])
            if not np.isclose(entry[-3:].sum(), np.sum((y - y.mean()) ** 2)):
                raise ValueError("inconsistent contrasts")
            for key in ["all", f"act{act}"]:
                blocks[key].append(entry)
    return blocks, cards


def analyze(blocks):
    if not blocks:
        return {}
    x = np.stack(blocks)
    mean = x.mean(0)
    return {
        "count": len(blocks),
        "agreed": int(x[:, 0].sum()),
        "absolute_return_gap": mean[1:3].tolist(),
        "future_pick_distance": mean[3:5].tolist(),
        "squared_contrast_share": (mean[5:] / mean[5:].sum()).tolist(),
    }


def main(k):
    validate(k)
    src = OUT / k / "labels.json"
    labels = json.loads(src.read_text())
    out = {
        "label": digest(src),
        "columns": ["change_option", "change_stream"],
        "third": "interaction",
    }
    catalog = graph()
    for h in ROLES:
        blocks = defaultdict(list)
        cards = Counter()
        for tag, label in labels.items():
            if not tag.startswith(h + "-"):
                continue
            part, c = collect(k, tag, label, catalog)
            cards.update(c)
            for key, obs in part.items():
                blocks[key].extend(obs)
        table = {key: analyze(data) for key, data in blocks.items()}
        out[h] = {"four_wins": table, "two_wins_new_card": dict(cards)}
        print(k, h, table["all"], cards, flush=True)
    write(Path(f"results/graph21-noise-{k}.json"), out)


if __name__ == "__main__":
    for arm in sys.argv[1:] or ["start", "fresh", "winfresh", "base"]:
        main(arm)
