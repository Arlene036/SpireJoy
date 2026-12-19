"""Does the meaning of a matched need generalize to new card pairs?

Offline diagnostic. Neither probe parameters nor its labels reach PPO or JoyRM.
A unit is a forced candidate, distinct linked held name and continuation stream.
"""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_use import evidence, key
from g16_semantics import summarize
from g17_collect import DATA, REPS
from g17_collect import TRAIN as OLD
from g18_collect import OUT, ROLES, TRAIN, digest, read, write
from kg_run import GRAPH

NEEDS = Path("knowledge/needs18.json")
DEST = Path("results/graph18-typed.json")


def vocabulary(g):
    tags = json.loads(NEEDS.read_text())
    nodes = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    links = defaultdict(list)
    roles = []
    for src, groups in sorted(g["sources"].items()):
        meta = nodes[src.removesuffix("_CARD")]["groups"]
        for node, members in zip(meta, groups, strict=True):
            if members:
                i = len(roles)
                roles.append(tags[node["need"]])
                for dst in set(members):
                    links[src, dst].append(i)
    values = sorted(set(roles))
    return dict(links), np.array([values.index(v) for v in roles]), values


def signature(links, codes, src, dst):
    return tuple(
        tuple(sorted({int(codes[i]) for i in links.get(edge, [])}))
        for edge in ((src, dst), (dst, src))
    )


def collisions(g, links, codes):
    counts = Counter()
    for vid, name in g["targets"].items():
        groups = g["sources"].get(name, [])
        c, points = summarize(name, vid, groups)
        counts.update(c)
        for a, b in combinations(points, 2):
            if any(a in m and b in m for m in groups):
                continue
            if (
                points[a]["features"] == points[b]["features"]
                and points[a]["edges"] == points[b]["edges"]
                and signature(links, codes, name, a) == signature(links, codes, name, b)
            ):
                counts["same_with_type"] += 1
    return counts


def instances(g, b, h, targets, links):
    idx, act, rep, a, _ = b["fork"]
    if rep not in REPS:
        return []
    ((p, r),) = [
        (p, r) for p, r in zip(g["picks"], g["kg"], strict=True) if p[-1] == idx
    ]
    if p[0] != act or r[0] != idx:
        raise ValueError("unaligned choice")
    kind, vid = p[2][a]
    name = targets.get(str(vid)) if kind == 17 else None
    if not name:
        return []
    _, deck, _, raw, x, _ = r
    pairs = []
    for held, copies in sorted(Counter(deck).items()):
        if name == held:
            continue
        fwd = links.get((name, held), [])
        rev = links.get((held, name), [])
        if not fwd and not rev:
            continue
        base = [
            int(h == "Silent"),
            act / 3,
            p[1] / 50,
            len(deck) / 30,
            deck.count(name),
            copies,
            np.clip((raw[a] - max(raw)) / 6, -2, 0),
            *x[a],
            len(fwd),
            len(rev),
        ]
        pairs.append((key(name, held), base, (fwd, rev)))
    return pairs


def observations(path, h, s, targets, links, counts):
    g, *lines = read(path)
    for b in lines:
        if b["fork"][2] not in REPS:
            continue
        counts["forced"] += 1
        rows = instances(g, b, h, targets, links)
        if not rows:
            continue
        counts["with_link"] += 1
        if not b["won"]:
            counts["censored"] += len(rows)
            continue
        if len(b["bosses"]) != 2:
            raise ValueError("incomplete terminal pair")
        bosses = [evidence(fight) for fight in b["bosses"].values()]
        counts["wins_with_link"] += 1
        for pair, base, edges in rows:
            played = any(set(pair) <= names for names, _, _ in bosses)
            passed = any(pair in relay for _, relay, _ in bosses)
            paid = sum(pair in paid for _, _, paid in bosses)
            if paid and not passed or passed and not played:
                raise ValueError("invalid relay")
            yield (
                s,
                h,
                pair,
                base,
                edges,
                [int(played), int(passed), int(paid > 0), int(paid == 2)],
            )


def collect(folder, seeds, targets, links):
    counts = Counter()
    rows = []
    for s in seeds:
        for h in ROLES:
            path = folder / f"{h}-{s}.gz"
            rows.extend(observations(path, h, s, targets, links, counts))
    print(folder, len(rows), counts, np.sum([x[-1] for x in rows], axis=0), flush=True)
    return counts, rows


def features(rows, codes, width):
    base = np.array([r[3] for r in rows], float)
    if codes is None:
        return base
    typed = np.zeros((len(rows), width * 2))
    for j, r in enumerate(rows):
        for d, ids in enumerate(r[4]):
            for i in ids:
                typed[j, d * width + codes[i]] = 1
    return np.hstack((base, typed))


def predict(x, y, z):
    # Fixed L2 penalty for every non-intercept coefficient. No tuning on G18.
    a = np.c_[np.ones(len(x)), x]
    w = np.zeros(a.shape[1])
    reg = np.eye(len(w)) * 4
    reg[0, 0] = 0
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(a @ w, -30, 30)))
        slope = p * (1 - p)
        step = np.linalg.solve(
            a.T @ (a * slope[:, None]) + reg, a.T @ (p - y) + reg @ w
        )
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(z)), z] @ w, -30, 30)))


def compare(seeds, y, pred):
    # Seed-cluster bootstrap. Both characters and all sibling continuations stay together.
    if not len(y):
        return None
    loss = (pred - y) ** 2
    log = -(np.log(pred) * y + np.log1p(-pred) * (1 - y))
    seeds, ix = np.unique(seeds, return_inverse=True)
    dist = loss[0] - loss[1]
    rng = np.random.default_rng(188)
    take = rng.integers(0, len(seeds), (5000, len(seeds)))
    boot = np.bincount(ix, weights=dist)[take].sum(1) / np.bincount(ix)[take].sum(1)
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "seeds": len(seeds),
        "brier": loss.mean(1)[:2].tolist(),
        "log_loss": log.mean(1)[:2].tolist(),
        "improvement": [
            float(dist.mean()),
            *np.quantile(boot, [0.025, 0.975]).tolist(),
        ],
        "shuffled_brier": np.quantile(loss.mean(1)[2:], [0, 0.5, 1]).tolist(),
        "shuffles_as_good": int((loss.mean(1)[2:] <= loss.mean(1)[1]).sum()),
    }


def report(train, test, codes, width):
    seen = {r[2] for r in train}
    y = np.array([r[-1] for r in train])
    t = np.array([r[-1] for r in test])
    seeds = np.array([r[0] for r in test])
    roles = np.array([r[1] for r in test])
    unseen = np.array([r[2] not in seen for r in test])
    rng = np.random.default_rng(181)
    split = {
        "all": np.ones(len(t), bool),
        "unseen": unseen,
        **{h: roles == h for h in ROLES},
    }
    X = features(train, codes, width)
    n = features(train, None, width).shape[1]
    result = {
        "widths": [n, X.shape[1]],
        "pairs": [len(seen), len({r[2] for r in test if r[2] not in seen})],
    }
    designs = [None, codes, *[rng.permutation(codes) for _ in range(32)]]
    models = [(features(train, c, width), features(test, c, width)) for c in designs]
    for j, name in enumerate(("played", "relay", "paid")):
        preds = np.stack([predict(x, y[:, j], z) for x, z in models])
        result[name] = {
            k: compare(seeds[m], t[m, j], preds[:, m]) for k, m in split.items()
        }
    return result


def main():
    from g11_eval import wait_for
    from g18_data import receipt

    if set(OLD) & set(TRAIN):
        raise ValueError("opening leakage")
    g = graph()
    links, codes, values = vocabulary(g)
    result = {
        "needs": digest(NEEDS),
        "graph": digest(GRAPH),
        "roles": values,
        "groups": len(codes),
        "structural": collisions(g, links, codes),
        "protocol": "Forced linked candidate and distinct partner name per winning stream. Fit G17, test G18 only. No tuning. Primary outcome paid, Brier baseline minus typed, 5000 seed-cluster draws. 32 group permutations. Unseen means unordered name pair absent from fit rows.",
    }
    counts, train = collect(DATA, OLD, g["targets"], links)
    result["train"] = {
        **counts,
        "rows": len(train),
        "outcomes": np.sum([r[-1] for r in train], 0).tolist(),
    }
    for arm in ("guide", "stale"):
        wait_for(receipt(arm))
        counts, test = collect(OUT / arm, TRAIN, g["targets"], links)
        table = report(train, test, codes, len(values))
        result[arm] = {"counts": counts, **table}
        print(arm, table["paid"], flush=True)
    write(DEST, result)


if __name__ == "__main__":
    main()
