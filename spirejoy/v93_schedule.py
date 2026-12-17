"""Equal-cost comparison of identity coverage and within-act context coverage."""

import json
from collections import Counter, defaultdict
from itertools import combinations

from effect_rules import load_vocab
from v9_collect import ROLES, read
from v9_data import decode
from v91_collect import history, offered, schedule
from v93_context import OUT, STARTS, census
from v93_profiles import AXES


def bins(rows, profiles):
    # Density bands with edges at 5, 10 and 15 percent. Unknown effects
    # contribute to the denominator only. These bins never enter the loss.
    n = sum(n for _, n in rows)
    if not n:
        raise ValueError("empty deck")
    freq = Counter()
    for key, count in rows:
        for tag in profiles.get(key, ()):
            freq[tag] += count
    return tuple(min(3, 20 * freq[tag] // n) for tag in AXES)


def contexts(tasks, profiles):
    from v8_model import N

    v = load_vocab()
    result = {}
    for role, s, path in tasks:
        role_data = read(path)
        if len(role_data) != 1:
            raise ValueError("non-natural record")
        needed = {i for *_, i in role_data[0]["picks"]}
        public = {}
        for row in decode(path.with_suffix(".bin")):
            if row["index"] not in needed:
                continue
            if row["dtype"] != 10:
                raise ValueError("unexpected menu")
            cards = []
            for i, sec in enumerate(row["sec"]):
                if sec == N.C.SEC["DECK"]:
                    key = int(row["cat"][i, N.C.XC["X_ID_MAIN"]])
                    count = round(float(row["cont"][i, N.C.SCTX_C["COUNT"]]) * 5)
                    cards.append((v[key][1].removesuffix("_CARD"), count))
            public[row["index"]] = bins(cards, profiles)
        if set(public) != needed:
            raise ValueError("incomplete public data")
        result[role, s] = public
    return result


def stats(selection, lookup, prior):
    groups = defaultdict(list)
    seen = set()
    for (s, act), index in selection.items():
        ids, bands = lookup[s, index]
        seen.update(ids)
        for key in ids:
            groups[act, key].append(bands)
    contrasts = 0
    for bands in groups.values():
        if any(
            sum(abs(p - q) for p, q in zip(x, y, strict=True)) >= 2
            for x, y in combinations(bands, 2)
        ):
            contrasts += 1
    return {
        "menus": len(selection),
        "distinct": len(seen),
        "new": len(seen - set(prior)),
        "contrasts": contrasts,
    }


def optimize(pool, base, lookup, prior):
    # Each accepted substitution strictly improves the objective while
    # retaining the coverage of previously untried identities in aggregate.
    result = base.copy()
    best = stats(result, lookup, prior)
    lower_bound = best["new"]

    def score(x):
        return x["contrasts"], x["new"], x["distinct"]

    while True:
        previous = best
        for cell, candidates in pool.items():
            for i in candidates:
                alt = {**result, cell: i}
                trial = stats(alt, lookup, prior)
                if trial["new"] >= lower_bound and score(trial) > score(best):
                    best = trial
                    result = alt
        if best == previous:
            return result, best


def plan(records, public, prior, starts):
    ref, _, _ = schedule(records, prior, starts)
    report = {}
    proposed = {}
    for role in ROLES:
        base = {}
        pool = defaultdict(list)
        lookup = {}
        for s in starts:
            menus = records[role, s]["picks"]
            for a, _, options, _, i in menus:
                lookup[s, i] = offered(options), public[role, s][i]
                if i in ref[role, s]:
                    base[s, a] = i
                    pool[s, a] = [
                        j
                        for b, _, more, _, j in menus
                        if a == b and len(more) == len(options)
                    ]
        updated, best = optimize(pool, base, lookup, prior[role])
        report[role] = {
            "identity": stats(base, lookup, prior[role]),
            "context": best,
            "changes": sum(i != updated[g] for g, i in base.items()),
        }
        for s in starts:
            proposed[role, s] = sorted(
                i for (parent, _), i in updated.items() if parent == s
            )
    return proposed, report


def build():
    tasks = census()
    records = {(r, s): read(p)[0] for r, s, p in tasks}
    prior = history()
    profiles = json.loads((OUT / "profiles.json").read_text())
    public = contexts(tasks, profiles)
    blocks = []
    selections = []
    for i in range(0, len(STARTS), 8):
        starts = STARTS[i : i + 8]
        menus, report = plan(records, public, prior, starts)
        blocks.append(report)
        selections.append([[r, s, menus[r, s]] for s in starts for r in ROLES])
    (OUT / "schedule.json").write_text(json.dumps(selections))
    (OUT / "coverage.json").write_text(json.dumps(blocks, indent=2) + "\n")
    print(blocks)


if __name__ == "__main__":
    build()
