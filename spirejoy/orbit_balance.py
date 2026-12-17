"""Plan a disjoint set of menu interventions with equal representation by act.

The schedule consumes offer sets and old intervention positions only. An
opening cannot be selected twice. None of these suffixes feeds the Orbit fit.
"""

import argparse
import json
from collections import Counter, defaultdict

from compass_data import extension
from orbit_trial import ROOT, validate_split
from reprise_expand import OPENINGS, PILOT
from tempo_data import paths
from tempo_trial import NATURAL, actors
from tempo_trial import ROOT as ORIGINAL
from v9_collect import ROLES, collect, read

DEST = ROOT / "balance"
STARTS = (*NATURAL, *OPENINGS)


def plan(used, candidates, per_act=4):
    """Greedily prefer unseen tokens, then unseen act contexts and sparse options."""
    tokens = defaultdict(set)
    contexts = defaultdict(set)
    chosen = {}
    limits = Counter()

    def include(key, card_ids):
        s, _, act = key
        for t in card_ids:
            tokens[t].add(s)
            contexts[t, act].add(s)

    for key, opts in used.items():
        include(key, opts)

    def stats():
        return {
            "types": [sum(len(x) >= k for x in tokens.values()) for k in range(1, 6)],
            "contexts": [
                sum(len(x) >= k for x in contexts.values()) for k in range(1, 6)
            ],
        }

    before = stats()

    def gain(key):
        s, _, act = key
        local = Counter(
            len(contexts.get((t, act), ()))
            for t in candidates[key]
            if s not in contexts.get((t, act), ())
        )
        old = Counter(
            len(tokens.get(t, ()))
            for t in candidates[key]
            if s not in tokens.get(t, ())
        )
        return (old[0], local[0], old[1], local[1], old[2], local[2], old[3], local[3])

    for _ in range(3 * per_act):
        available = [
            k
            for k in sorted(candidates)
            if k[0] not in chosen and limits[k[2]] < per_act and k not in used
        ]
        if not available:
            raise ValueError("incomplete act quota")
        s, i, act = key = max(available, key=gain)
        if not any(gain(key)):
            raise ValueError("incomplete productive act quota")
        chosen[s] = i
        limits[act] += 1
        include(key, candidates[key])
    return chosen, {"before": before, "planned": stats(), "quota": dict(limits)}


def schedule():
    validate_split()
    if len(STARTS) != len(set(STARTS)):
        raise ValueError("overlapping opening groups")
    used = {k: {} for k in ROLES}
    candidates = {k: {} for k in ROLES}

    def add(k, s, p):
        main, *branches = read(p)
        positions = {b["fork"][0] for b in branches}
        for act, _, offers, _, i in main["picks"]:
            if len(offers) < 2:
                continue
            key = s, i, act
            options = {t for kind, t in offers if kind == 17}
            if i in positions:
                if key in used[k]:
                    raise ValueError("repeated intervention")
                used[k][key] = options
            elif s in STARTS:
                candidates[k][key] = options

    for _, k, s, p in paths():
        add(k, s, p)
    for k, s, _, p in extension():
        add(k, s, p)
    for sub in ("new", "extra"):
        for p in sorted((PILOT / sub).glob("*.gz")):
            k, s = p.stem.split("-")
            add(k, int(s), p)
    manifests = {}
    report = {}
    for k in ROLES:
        chosen, d = plan(used[k], candidates[k])
        manifests.update({f"{k}-{s}": i for s, i in chosen.items()})
        report[k] = d
    if sum(map(len, used.values())) != 283:
        raise ValueError("unexpected base archive")
    return manifests, report


def run(jobs):
    files = actors("collect")
    roots, report = schedule()
    print("planned", report, flush=True)
    collect(
        DEST, files[:2], STARTS, "sweep", jobs, roots=roots, sparse=True, draft=files[2]
    )
    for key, idx in roots.items():
        role, s = key.split("-")
        prior = PILOT if int(s) in OPENINGS else ORIGINAL
        original = read(prior / "new" / (key + ".gz"))[0]
        g, *branches = read(DEST / (key + ".gz"))
        act, _, opts, _, _ = next(r for r in original["picks"] if r[-1] == idx)
        n = len(opts)
        if g != original or [b["fork"] for b in branches] != [
            [idx, act, 0, j, n] for j in range(n)
        ]:
            raise ValueError("incomplete replay")
        report[role]["options"] = report[role].get("options", 0) + n
    (DEST / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print("finished", report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    run(cli.parse_args().jobs)
