"""Evaluation probes. None of these functions or card lists feed the training job."""

from collections import Counter, defaultdict

import numpy as np

from cascade_reward import transfers
from effect_rules import load_vocab
from prism_cache import files
from prism_collect import TRAIN
from stride_coverage import names
from v5_report import CARDS
from v9_collect import read
from v9_score import raw


def ascent(boss, examples=None):
    """Increasing damage and repeated equal output are separate observations.

    Ignore non-damaging plays. Group multi-target / multi-hit effects at source.
    Separately flag paths with evidence of resupply and turns four or later.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(e[0] for _, e in events)), detail=True)
    supply, _ = transfers(events, graph)
    endpoint = {}
    for i, (t, _, _, e) in events:
        if e[0] == "enemy":
            endpoint.setdefault(t, i)
    damage = defaultdict(Counter)
    for i, node, amount in graph["ledger"]:
        t, _, _, e = events[i][1]
        u, _, _, play = events[node][1]
        if (
            e[0] == "hit"
            and amount > 0
            and t == u
            and t > 0
            and not play[3]
            and i < endpoint.get(t, len(events))
        ):
            damage[t][node] += amount
    flags = set()
    for t, hits in damage.items():
        nodes = sorted(hits)

        # Group by equality only. A copy or generated duplicate may be involved.
        def record(key, source, t=t, hits=hits):
            if examples is not None and key not in examples:
                examples[key] = (
                    t,
                    [(events[j][1][3][2], int(hits[j])) for j in source],
                )

        last_play = {}
        for j in nodes:
            uid = events[j][1][3][1]
            previous = last_play.get(uid)
            last_play[uid] = j
            if previous is None:
                continue
            between = [
                e
                for _, (*_, e) in events[previous + 1 : j]
                if e[0] in ("gen", "draw", "play") and e[1] == uid
            ]
            if (
                between
                and between[-1][0] == "draw"
                and not any(e[0] == "gen" for e in between)
            ):
                flags.add("redraw")
                record("redraw", (previous, j))
        repeated = defaultdict(list)
        for j in nodes:
            key = (events[j][1][3][2], hits[j])
            repeated[key].append(j)
            if len(repeated[key]) == 3:
                record("steady", repeated[key])
                flags.add("steady")
                if t >= 4:
                    flags.add("steady_late")
        for a, b, c in zip(nodes, nodes[1:], nodes[2:]):
            if hits[a] < hits[b] < hits[c]:
                record("rise", (a, b, c))
                flags.add("rise")
                if any(supply[j] for j in (a, b, c)):
                    flags.add("resupplied")
                if t >= 4:
                    flags.add("late")
    return flags


def outside_score(g, examples=None):
    if not g["won"]:
        return set()
    if len(g["bosses"]) != 2:
        raise ValueError("missing final fight")
    return set.union(
        *(ascent(g["bosses"][i], examples) for i in sorted(g["bosses"], key=int))
    )


def available(g, index):
    """First later fight with a recorded combat decision. Fail closed on gaps."""
    ids = g["fights_at_decision"]
    observed = [i for i in ids if i is not None]
    if (
        observed != sorted(observed)
        or set(observed) != set(range(len(g["suffix"])))
        or ids[index] is not None
    ):
        return None
    return next((i for i in ids[index + 1 :] if i is not None), len(g["suffix"]))


def coverage(role, starts=TRAIN):
    vocab = load_vocab()
    counts = {c: Counter() for c in CARDS[role]}
    total = Counter()
    for s in starts:
        dest, (path, _, _) = files(role, s)
        (g,) = read(path)
        with np.load(dest) as d:
            indices, offsets, z, temp, act, route = (
                d[k] for k in ("idx", "offsets", "logit", "temp", "action", "route")
            )
        pos = {i: j for j, i in enumerate(indices)}
        for _, _, opts, c, i in g["picks"]:
            if len(opts) == 1:
                continue
            j = pos[i]
            if act[j] != c or route[j] != 0:
                raise ValueError("missing on-policy choice")
            az = z[offsets[j] : offsets[j + 1]].astype(float)
            if len(az) != len(opts):
                raise ValueError("incomplete menu")
            total["menus"] += 1
            for tag, scale in [("base", temp[j]), ("sample", 1)]:
                p = np.exp((az - az.max()) * scale)
                p /= p.sum()
                total[tag + "_rare_menu"] += int(p.min() < 0.01)
                total[tag + "_rare_taken"] += int(p[c] < 0.01)
            cards = names(vocab, opts)
            for key in set(cards.values()) & counts.keys():
                row = counts[key]
                row["offered"] += 1
                if cards.get(c) != key:
                    continue
                row["took"] += 1
                start = available(g, i)
                if start is None or start == len(g["suffix"]):
                    row["no_window"] += 1
                    continue
                # A copy with the same identity may already be in the deck.
                kinds = {
                    e[0]
                    for b in g["suffix"][start:]
                    for _, (*_, e) in b["events"]
                    if e[0] in ("draw", "play") and e[2].removesuffix("_CARD") == key
                }
                for k in ("draw", "play"):
                    row[k] += int(k in kinds)
                row["play_and_win"] += int("play" in kinds and g["won"])
    return {"totals": total, "cards": counts}
