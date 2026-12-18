"""JoyRM 12. Productive redraws and multi-stage resource transfers, with one payment."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from joyrm.mesh import MeshRewardModel
from joyrm.realized import timeline
from v9_score import raw


def rhythm(boss, deck, total):
    """Inspect two adjacent turns at a time. Each outcome has only one sink.

    A rapid return needs an intervening draw, even for automatic plays.
    Follow direct transfer edges to include enablers of actual damage or spent block.
    """
    events, plays = timeline(boss)
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    if total <= 0:
        raise ValueError("missing battle damage")

    def valid(i):
        return i in plays and not plays[i].generated and plays[i].key in deck

    # A link has to be between distinct permanent instances, not a replay.
    parents = {}
    depth = {}
    for i, p in plays.items():
        parents[i] = [
            q
            for q in graph["parents"][i]
            if valid(i)
            and valid(q)
            and plays[q].uid != p.uid
            and plays[q].turn == p.turn
        ]
        depth[i] = max((depth[q] + 1 for q in parents[i]), default=0)

    outcomes = []
    productive = set()
    for j, i, amt in graph["ledger"]:
        tag = events[j][1][-1][0]
        if i not in plays or not valid(i) or tag not in ("hit", "incoming") or amt <= 0:
            continue
        # One credit per ledger entry, even in a diamond-shaped resource graph.
        path = set()
        todo = [i]
        while todo:
            node = todo.pop()
            if node not in path:
                path.add(node)
                todo.extend(parents[node])
        productive.update(path)
        outcomes.append((j, i, tag, amt, path))

    draws = defaultdict(int)
    used = defaultdict(int)
    last = {}
    pending = {}
    returns = {}
    for i, (t, _, _, a) in events:
        if not t or a[0] not in ("draw", "discard", "gen", "play", "burn"):
            continue
        u, k = a[1:3]
        if a[0] == "draw":
            pending[u] = (i, t, k, not a[3])
            draws[t] += 1
        elif a[0] in ("burn", "gen"):
            pending.pop(u, None)
            last.pop(u, None)
        elif a[0] == "discard":
            # A discarded card can itself play automatically. Otherwise the
            # intervening discard is not evidence of a draw on the next play.
            if u in pending:
                pending[u] = (*pending[u][:4], i)
        elif a[0] == "play":
            before = last.pop(u, None)
            d = pending.pop(u, None)
            if not valid(i) or i not in productive:
                continue
            p = plays[i]
            last[u] = p
            if (
                not d
                or d[2] != k
                or (len(d) > 4 and not (p.auto and p.source is not None and t == d[1]))
            ):
                continue
            if t == d[1]:
                used[t] += 1
            if (
                not before
                or before.key != k
                or before.end >= d[0]
                or t - before.turn > 1
            ):
                continue
            returns[i] = {
                "first": before.i,
                "draw": d[0],
                "play": i,
                "turn": t,
                "uid": u,
                "key": k,
                "extra": d[3],
                "automatic": p.auto,
            }

    charged = []
    for j, i, tag, amt, path in outcomes:
        ids = sorted(path & returns.keys())
        if not ids and depth[i] < 2:
            continue
        charged.append(
            {
                "index": j,
                "sink": i,
                "turn": plays[i].turn,
                "type": tag,
                "amount": amt,
                "depth": depth[i],
                "returns": ids,
            }
        )
    if sum(e["amount"] for e in charged if e["type"] == "hit") > total:
        raise ValueError("overlapping damage")
    strongest = {}
    for route in ("redraw", "relay"):
        best = {"score": 0.0, "start": None}
        for start in sorted(
            {x for a in charged for x in [max(1, a["turn"] - 1), a["turn"]]}
        ):
            interval = (start, start + 1)
            slices = [
                a
                for a in charged
                if a["turn"] in interval
                and (a["returns"] if route == "redraw" else a["depth"] >= 2)
            ]
            damage = sum(a["amount"] for a in slices if a["type"] == "hit")
            if damage <= 0:
                continue
            # A returned support card used only for defense is valid evidence
            # within a damage window. Defense alone cannot start one.
            nodes = sorted(
                {
                    i
                    for a in slices
                    for i in (a["returns"] if route == "redraw" else [a["sink"]])
                }
            )
            n = len(nodes)
            repeat = len({plays[i].turn for i in nodes}) >= 2
            seen = sum(draws[t] for t in interval)
            paid = sum(used[t] for t in interval)
            share = paid / max(1, seen)
            score = sqrt(min(1, 3 * damage / total) * min(1, n / 3)) * (
                0.60 + 0.20 * repeat + 0.20 * share
            )
            if score > best["score"]:
                best = {
                    "score": score,
                    "start": start,
                    "damage": damage,
                    "nodes": nodes,
                    "draws": seen,
                    "used": paid,
                    "sustained": repeat,
                }
        strongest[route] = best
    return {"rapid": list(returns.values()), "settlements": charged, **strongest}


def payment(base, overlap, flow):
    if not all(0 <= x <= 1 for x in (base, overlap, flow)):
        raise ValueError("invalid scores")
    j = base + (1 - base) * (0.15 * overlap + 0.80 * flow)
    return j, 0.10 + 0.90 * j * j


class CadenceRewardModel(MeshRewardModel):
    version = "JoyRM/12"

    def evaluate(self, game):
        r = super().evaluate(game)
        if not game.get("won"):
            return r
        deck = {k if isinstance(k, str) else k[0] for k in game["deck"]}
        windows = [
            rhythm(b, deck, f["effective_damage"])
            for b, f in zip(game["bosses"].values(), r["fights"], strict=True)
        ]
        flow = mean(max(f["redraw"]["score"], f["relay"]["score"]) for f in windows)
        j, y = payment(r["cohort_joy"], r["continuity"], flow)
        r.update(
            mesh_joy=r["joy"],
            mesh_reward=r["reward"],
            rhythm=windows,
            flow_score=flow,
            joy=j,
            reward=y,
        )
        return r
