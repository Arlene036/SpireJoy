"""Collect another all-action menu on distinct starts for underexposed tokens.

Schedule before examining any rewards. Count each anonymous option type once
per independent opening. Never use card identities, policies or success to
break a tie. This pilot stays out of all Tempo fits and evaluation estimates.
"""

import argparse
import json
from collections import Counter, defaultdict

from tempo_data import paths
from tempo_trial import NATURAL, ROOT, actors
from v9_collect import ROLES, collect, digest, read


def choose(known, candidates, budget, priority=(0, 1, 2)):
    seen = defaultdict(set)
    for token, starts in known.items():
        seen[token].update(starts)
    todo = dict(candidates)
    picked = {}
    while todo and len(picked) < budget:

        def gain(key, todo=todo):
            start, _ = key
            scores = Counter(len(seen[t]) for t in todo[key] if start not in seen[t])
            return tuple(scores[i] for i in priority)

        key = max(sorted(todo), key=gain)
        if not any(gain(key)):
            break
        start, index = key
        picked[start] = index
        for t in todo[key]:
            seen[t].add(start)
        todo = {k: v for k, v in todo.items() if k[0] != start}
    return picked, seen


def schedule(budget, revisit=False):
    seen = {r: defaultdict(set) for r in ROLES}
    screens = {r: {} for r in ROLES}
    for source, role, start, path in paths():
        main, *branches = read(path)
        roots = {r["fork"][0] for r in branches}
        for _, _, opts, _, i in main["picks"]:
            tokens = {o for k, o in opts if k == 17}
            if i in roots:
                for t in tokens:
                    seen[role][t].add(start)
            elif source == "new" and len(opts) > 1:
                screens[role][start, i] = tokens
    roots = {}
    stats = {}
    for role in ROLES:
        initial = seen[role]
        selected, after = choose(initial, screens[role], budget)
        if revisit:
            other = {k: v for k, v in screens[role].items() if k[0] not in selected}
            initial = after
            selected, after = choose(initial, other, budget, (1, 2))
        roots.update({f"{role}-{s}": i for s, i in selected.items()})

        def hist(x):
            return [sum(len(v) >= j for v in x.values()) for j in (1, 2, 3)]

        stats[role] = {
            "before": hist(initial),
            "after": hist(after),
            "added": len(selected),
        }
    return roots, stats


def pilot(jobs, revisit=False):
    files = actors("collect")
    folder = ROOT / ("revisit" if revisit else "depth")
    selected, stats = schedule(8, revisit)
    print(stats, flush=True)
    collect(
        folder,
        files[:2],
        NATURAL,
        "sweep",
        jobs,
        roots=selected,
        sparse=True,
        draft=files[2],
    )
    for key, i in selected.items():
        role = key.split("-")[0]
        ref = read(ROOT / "new" / f"{key}.gz")[0]
        g, *rows = read(folder / f"{key}.gz")
        act, _, opts, _, _ = next(m for m in ref["picks"] if m[-1] == i)
        if g != ref or [r["fork"] for r in rows] != [
            [i, act, 0, a, len(opts)] for a in range(len(opts))
        ]:
            raise ValueError("invalid continuation")
        stats[role]["options"] = stats[role].get("options", 0) + len(rows)
    (folder / "coverage.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return stats


def audit():
    """Verify both batches, counting contexts per character and opening."""
    out = {}
    used = set()
    for folder, revisit in [("depth", False), ("revisit", True)]:
        directory = ROOT / folder
        expected = directory / "roots.json"
        keys = set(json.loads(expected.read_text()))
        if keys & used or {p.stem for p in directory.glob("*.gz")} != keys:
            raise ValueError("repeated context or incomplete pilot")
        counts = pilot(1, revisit)
        if revisit and any(
            counts[k]["before"] != out["depth"]["coverage"][k]["after"] for k in ROLES
        ):
            raise ValueError("changed schedule")
        used.update(keys)
        out[folder] = {
            "coverage": counts,
            "roots": digest(expected),
            "manifest": digest(directory / "config.json"),
        }
    (ROOT / "coverage.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--revisit", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit()
    else:
        pilot(args.jobs, args.revisit)
