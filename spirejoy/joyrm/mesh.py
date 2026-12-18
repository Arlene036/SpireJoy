"""JoyRM 11. Match actual transfers across bosses and follow individual opening draws."""

import json
from collections import Counter
from itertools import combinations
from math import sqrt
from pathlib import Path

from joyrm import MODEL
from joyrm.cohort import CohortRewardModel
from joyrm.realized import timeline
from v9_score import raw


def openings(boss, plays, eligible):
    """An opportunity ends on re-draw or use, even if a copy was retained for later."""
    live = {}
    made = set()
    rows = []
    consumed = {
        i for p in plays.values() for k in ("burn", "discard") for i, _ in p.events[k]
    }
    last = max(t for _, (t, *_) in boss["events"])
    for i, (t, _, _, a) in boss["events"]:
        tag = a[0]
        if tag not in ("gen", "draw", "play", "burn", "discard"):
            continue
        u, key = a[1:3]
        if tag == "gen":
            made.add(u)
        row = live.pop(u, None)
        if row is not None:
            row.update(end=i)
            if key != row["key"] or tag == "gen":
                row["result"] = "ambiguous"
            elif tag == "play" or i in consumed:
                row["result"] = tag
                row["later"] = t > row["turn"]
        if (
            tag == "draw"
            and a[3]
            and 1 <= t <= 6
            and t < last
            and key in eligible
            and u not in made
        ):
            row = {
                "key": key,
                "uid": u,
                "turn": t,
                "draw": i,
                "result": "idle",
                "end": None,
                "later": False,
            }
            rows.append(row)
            live[u] = row
    return [r for r in rows if r["result"] != "ambiguous"]


def friction(fights, exempt=frozenset()):
    """Matching names require independent misses. Successful uses dilute each rate."""
    counts = []
    for f in fights:
        rows = f["opening"]
        counts.append(
            (
                Counter(r["key"] for r in rows if r["result"] == "idle"),
                Counter(r["key"] for r in rows),
            )
        )
    (m, a), (n, b) = counts
    shared = []
    for k in sorted((m.keys() & n.keys()) - exempt):
        shared.append(
            {
                "key": k,
                "misses": [m[k], n[k]],
                "chances": [a[k], b[k]],
                "weight": min(m[k] / a[k], n[k] / b[k]),
            }
        )
    w = sum(r["weight"] for r in shared)
    return shared, w / (2 + w)


def channels(boss, deck, eligible, growth, tail, damage):
    """Split a single budget among all distinct pairs on the path to an outcome."""
    events, plays = timeline(boss)
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    keys = {i: p.key for i, p in plays.items() if not p.generated and p.key in deck}
    # Only direct edges, even for chains. A resource may arrive on an earlier turn.
    routes = {}
    for i, parents in graph["parents"].items():
        routes[i] = set()
        for p in parents:
            if i not in keys or p not in keys or keys[p] == keys[i]:
                continue
            routes[i].update(routes[p])
            routes[i].add(tuple(sorted([keys[p], keys[i]])))

    sources = {g["index"]: g["key"] for g in growth["grants"]}
    strength = {
        h["hit"]: {tuple(sorted([h["key"], sources[int(j)]])) for j in h["sources"]}
        for h in growth["hits"]
    }
    packets = []
    seen = set()

    def add(i, kind, amount, pairs):
        if not pairs or amount <= 0:
            return
        if i in seen and kind != "incoming":
            raise ValueError("overlap")
        seen.add(i)
        packets.append(
            {"index": i, "kind": kind, "amount": amount, "pairs": sorted(pairs)}
        )

    for i, node, n in graph["ledger"]:
        tag = events[i][1][3][0]
        if tag not in ("hit", "incoming"):
            raise ValueError("unexpected settlement")
        add(i, tag, n, routes[node] | strength.get(i, set()))
    for row in tail["packets"]:
        pairs = set(combinations(sorted(row["sources"]), 2))
        add(row["index"], "delayed", row["supported"], pairs)
    # Defensive credit is limited by enemy damage dealt by the player. No HP term.
    block = sum(p["amount"] for p in packets if p["kind"] == "incoming")
    scale = min(1, damage * 0.5 / block) if block else 0
    total = damage + block * scale
    weights = Counter()
    for p in packets:
        p["fraction"] = p["amount"] * (scale if p["kind"] == "incoming" else 1) / total
        for pair in p["pairs"]:
            weights[pair] += p["fraction"] / len(p["pairs"])
    if not 0 <= sum(weights.values()) <= 1 + 1e-9:
        raise ValueError("overpaid links")
    return {
        "opening": openings(boss, plays, eligible),
        "packets": packets,
        "weights": [[a, b, v] for (a, b), v in sorted(weights.items())],
    }


def shared(fights):
    a, b = ({(i, j): x for i, j, x in f["weights"]} for f in fights)
    overlap = [
        {"pair": k, "shares": [a[k], b[k]], "common": min(a[k], b[k])}
        for k in sorted(a.keys() & b.keys())
    ]
    overlap.sort(key=lambda p: -p["common"])
    return overlap, sqrt(min(1, sum(p["common"] for p in overlap)))


def payment(j, x, d):
    if not all(0 <= a <= 1 for a in (j, x, d)):
        raise ValueError("invalid factors")
    score = (0.60 * j + 0.40 * x) * (1 - 0.30 * d)
    return score, 0.1 + 0.9 * score**2


class MeshRewardModel(CohortRewardModel):
    version = "JoyRM/11"

    def __init__(self, model=MODEL):
        super().__init__(model)
        meta = json.loads(Path(model).read_text())
        if "mesh_eligible" in meta:
            self.review = frozenset(meta["mesh_eligible"])
        else:
            from mesh_rewards import eligible

            self.review = frozenset(eligible())

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        deck = {k if isinstance(k, str) else k[0] for k in game["deck"]}
        fights = [
            channels(b, deck, self.review & deck, g, t, f["effective_damage"])
            for b, g, t, f in zip(
                game["bosses"].values(),
                r["growth_flow"],
                r["delayed"],
                r["fights"],
                strict=True,
            )
        ]
        same, x = shared(fights)
        # A reserve copy of a repeatedly productive component is not off-plan.
        # Also avoid charging a functional gap twice.
        exempt = {k for row in same for k in row["pair"]}
        for m in r["matches"]:
            if all(m["proofs"]):
                exempt.add(m["anchor"])
                for fight in m["proofs"]:
                    exempt.update(p["partner"] for p in fight)
        exempt.update(a["key"] for a in r["audit"] if a["severity"])
        possible, raw = friction(fights)
        missed, d = friction(fights, exempt)
        j, y = payment(r["joy"], x, d)
        r.update(
            cohort_joy=r["joy"],
            cohort_reward=r["reward"],
            channels=fights,
            shared_pairs=same,
            continuity=x,
            sheltered=[row for row in possible if row["key"] in exempt],
            raw_friction=raw,
            missed=missed,
            friction=d,
            joy=j,
            reward=y,
        )
        return r
