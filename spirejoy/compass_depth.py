"""Post-fit experiment on breadth across acts, independent of card identity and outcomes."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import chain

from compass_data import extension
from compass_trial import ROOT
from tempo_data import paths
from tempo_trial import NATURAL, actors
from v9_collect import ROLES, collect, digest, read

FOLDER = ROOT / "breadth"


def plan(known, pool, budget):
    covered = defaultdict(set)
    acts = defaultdict(set)
    for s, act, items in known:
        for code in items:
            covered[code].add(s)
            acts[code].add(act)

    def summary():
        return {
            f"at_least_{n}_{tag}": sum(len(v) >= n for v in d.values())
            for tag, d in [("acts", acts), ("openings", covered)]
            for n in (1, 2, 3)
        }

    initial = summary()
    remaining = dict(pool)
    chosen = {}
    while remaining and len(chosen) < budget:

        def value(key, remaining=remaining):
            s, _ = key
            act, tokens = remaining[key]
            c = Counter(
                len(acts[t])
                for t in tokens
                if t in acts and s not in covered[t] and act not in acts[t]
            )
            return (
                c[1],
                c[2],
                sum(1 for t in tokens if t in covered and s not in covered[t]),
            )

        key = max(sorted(remaining), key=value)
        if not any(value(key)):
            break
        s, i = key
        chosen[s] = i
        act, tokens = remaining[key]
        for t in tokens:
            covered[t].add(s)
            acts[t].add(act)
        remaining = {k: v for k, v in remaining.items() if k[0] != s}
    return chosen, {"before": initial, "after": summary()}


def schedule():
    known = {k: [] for k in ROLES}
    candidates = {k: {} for k in ROLES}
    blocked = set()
    for group, role, s, path in chain(
        paths(), (("extension", k, s, f) for k, s, _, f in extension())
    ):
        main, *branches = read(path)
        used = {x["fork"][0] for x in branches}
        for act, _, opts, _, i in main["picks"]:
            tokens = {t for kind, t in opts if kind == 17}
            if i in used:
                known[role].append((s, act, tokens))
                blocked.add((role, s, i))
            elif group == "new" and len(opts) > 1 and any(k == 18 for k, _ in opts):
                candidates[role][s, i] = act, tokens
    roots = {}
    report = {}
    for k in ROLES:
        pool = {key: v for key, v in candidates[k].items() if (k, *key) not in blocked}
        picks, report[k] = plan(known[k], pool, 8)
        roots.update({f"{k}-{s}": i for s, i in picks.items()})
    return roots, report


def run(jobs):
    files = actors("collect")
    roots, report = schedule()
    print(report, flush=True)
    collect(
        FOLDER,
        files[:2],
        NATURAL,
        "sweep",
        jobs,
        roots=roots,
        sparse=True,
        draft=files[2],
    )
    from tempo_trial import ROOT as old

    if {p.stem for p in FOLDER.glob("*.gz")} != set(roots):
        raise ValueError("invalid file list")
    results = {role: Counter() for role in ROLES}
    for key, i in roots.items():
        role = key.split("-")[0]
        ref = read(old / "new" / (key + ".gz"))[0]
        main, *suffix = read(FOLDER / (key + ".gz"))
        act, _, offers, _, _ = next(r for r in ref["picks"] if r[-1] == i)
        if ref != main or [r["fork"] for r in suffix] != [
            [i, act, 0, j, len(offers)] for j in range(len(offers))
        ]:
            raise ValueError("unmatched intervention")
        skip = next(j for j, (k, _) in enumerate(offers) if k == 18)
        wins = sum(t["won"] for t in suffix)
        results[role].update(
            menus=1,
            options=len(offers),
            wins=wins,
            win_ties=int(wins in (0, len(offers))),
            both_win=int(suffix[skip]["won"] and wins >= 2),
        )
    output = {
        "roots": digest(FOLDER / "roots.json"),
        "manifest": digest(FOLDER / "config.json"),
        "coverage": report,
        "counts": results,
    }
    (ROOT / "breadth.json").write_text(json.dumps(output, indent=2))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    run(p.parse_args().jobs)
