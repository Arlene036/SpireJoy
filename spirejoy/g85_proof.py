"""Independent diagnostics on actual hands, payouts and deck compression."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g29_usage import name, vocab
from g53_screen import execute
from g57_context import GRAPH, SUPPORT
from g70_panel import distribution
from g81_settlement import observe
from g83_diverge import summarize
from g84_hold import flags
from g85_eval import file, read
from g85_play import settings, stamp
from joyrm.realized import timeline
from v8_collect import digest


def cycle(battle):
    """Classify by the smallest observed stable pool after an active burn."""
    out = Counter(fights=1)
    if not battle.get("zones") or not battle.get("original"):
        out.update(unknown=1)
        return out
    first, n = battle["original"]
    original = range(first, first + n)
    seq, plays = timeline(battle)
    burn = {
        i: a[1]
        for p in plays.values()
        for i, a in p.events["burn"]
        if a[1] != p.uid and a[1] in original
    }
    out["active"] = len(set(burn.values()))
    out["has_active"] = int(bool(burn))
    if not burn:
        return out
    stable = []
    for j, _, zones in battle["zones"]:
        if zones[3] or not any(i < j and uid in zones[4] for i, uid in burn.items()):
            continue
        stable.append((j, sum(len(a) for a in zones[:3])))
    if not stable:
        out.update(no_snapshot=1)
        return out
    for ceiling in (8, 12, None):
        key = str(ceiling) if ceiling else "any"
        start = next(
            (j for j, size in stable if ceiling is None or size <= ceiling), None
        )
        if start is None:
            continue
        seen = set()
        same_name, same_uid, across = Counter(), Counter(), defaultdict(set)
        last_hit = {}
        draws = {}
        for i, (_, _, _, e) in seq:
            if i < start:
                continue
            if e[0] == "draw":
                draws[e[1]] = i
            p = plays.get(i)
            if (
                not p
                or p.auto
                or not any(a[5][0] == "self" for _, a in p.events["hit"])
            ):
                continue
            same_name[p.turn, p.key] += 1
            if p.uid not in original:
                continue
            same_uid[p.turn, p.uid] += 1
            across[p.uid].add(p.turn)
            if p.uid in last_hit and draws.get(p.uid, -1) > last_hit[p.uid]:
                seen.add("drawn_again")
            last_hit[p.uid] = p.end
        seen.add("observed")
        if any(x >= 2 for x in same_name.values()):
            seen.add("name")
        if any(x >= 2 for x in same_uid.values()):
            seen.add("instance")
        if any(x >= 3 for x in same_uid.values()):
            seen.add("three")
        if any(len(x) >= 2 for x in across.values()):
            seen.add("across")
        out.update(f"{key}_{v}" for v in seen)
    return out


def one(job):
    k, r, keys = job
    h = r["hero"]
    g = json.loads(execute(*settings(k, h, r["opening"], False)).stdout)
    if any(g[t] != r[t] for t in ("won", "floor", "picks")):
        raise ValueError("failed replay")
    first = {}
    for (_, _, offer, idx, _), n in zip(g["picks"], g["completed"], strict=True):
        kind, cid = offer[idx]
        if kind == 17:
            first.setdefault(name(vocab()[cid][1]), n)
    matches = keys & first.keys()
    recorded = {
        t: Counter(runs=1, later=int(first[t] < len(g["bosses"]))) for t in matches
    }
    boss = Counter()
    marks = set()
    for j in range(len(g["bosses"])):
        b = g["bosses"][str(j)]
        if h == "Ironclad" and b["room"] == "boss":
            boss.update(cycle(b))
        if h == "Silent":
            marks.update(flags(b))
        if not any(first[t] <= j for t in matches):
            continue
        tags = observe(b)
        for t in matches & tags.keys():
            if first[t] <= j:
                recorded[t].update(tags[t])
    for key, x in recorded.items():
        for metric, tag in (
            ("played", "play"),
            ("repeat", "repeat"),
            ("direct8", "contributed"),
        ):
            if bool(x[metric]) != (tag in r["usage"][key]):
                raise ValueError("inconsistent utilization evidence")
        x.update(
            used=int(bool(x["played"])),
            repeated=int(bool(x["repeat"])),
            triggered=int(bool(x["generated"] + x["marked"])),
            delayed=int(bool(x["ticks"])),
        )
    return h, recorded, boss, marks


def contexts(rs):
    roles = json.loads(GRAPH.read_text())["roles"]
    result = {}
    for r in rs:
        for (_, _, offer, idx, at), (j, deck, _, raw, edges, z) in zip(
            r["picks"], r["context57"], strict=True
        ):
            names = [
                name(vocab()[cid][1]) if kind == 17 else None for kind, cid in offer
            ]
            card = np.array([a == 17 for a, _ in offer])
            bias = np.asarray(edges) @ COEFS["strong"]
            on = distribution(np.array(raw), bias, card, 0.35)
            off = distribution(np.array(raw), 0 * bias, card, 0.35)
            p = np.exp(z - np.max(z))
            if at != j or not np.allclose(p / p.sum(), on, atol=5e-6, rtol=0):
                raise ValueError("graph mismatch")
            for t in set(names).intersection(SUPPORT):
                n = sum(name(x) in roles[SUPPORT[t]] for x in deck)
                mask = np.asarray(names) == t
                bucket = result.setdefault(t, {}).setdefault(
                    "higher" if n >= 3 else "lower", Counter()
                )
                bucket.update(
                    menus=1,
                    picks=int(names[idx] == t),
                    on=float(on[mask].sum()),
                    off=float(off[mask].sum()),
                )
    return result


def main(k, workers):
    panel = Path("results/graph15.json")
    keys = {h: set(x) for h, x in json.loads(panel.read_text())["community"].items()}
    games = read(k)
    records = {h: {t: Counter() for t in names} for h, names in keys.items()}
    bosses = Counter()
    paid = Counter()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(k, r, keys[h]) for h in HEROES for r in games[h]]
        for i, (h, rec, b, marks) in enumerate(pool.map(one, jobs), 1):
            for t, x in rec.items():
                records[h][t].update(x)
            bosses.update(b)
            paid.update(marks)
            if i % 500 == 0:
                print(k, i, flush=True)
    result = {
        "source": digest(Path(__file__)),
        "data": digest(file(k)),
        "actor": stamp(k),
        "bosses": bosses,
        "paid": paid,
        "usage": records,
        "contexts": {h: contexts(games[h]) for h in HEROES},
    }
    if k == "rank":
        result["changes"] = {}
        for other, scale in (("off", 0), ("boost", 4)):
            right = read(other)
            result["changes"][other] = {
                h: summarize(zip(games[h], right[h], strict=True), scale, vocab())
                for h in HEROES
            }
    Path(f"results/graph85-{k}-proof.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
