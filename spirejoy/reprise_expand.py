"""Coverage pilot for the next fit. No Reprise training or evaluation inputs change."""

import argparse
import json
from collections import defaultdict

from compass_data import extension
from reprise_trial import DEV, ROOT, validate_split
from soft_fit import check
from tempo_data import paths
from tempo_depth import choose
from tempo_trial import actors
from v9_collect import ROLES, collect, read

OPENINGS = range(96892000, 96892032)
PILOT = ROOT / "expansion"


def validate():
    validate_split()
    if not (DEV.stop <= OPENINGS.start < OPENINGS.stop < 96900000):
        raise ValueError("not in reserved training range")


def coverage():
    known = {r: defaultdict(set) for r in ROLES}

    def count(role, s, p):
        g, *branches = read(p)
        taken = {r["fork"][0] for r in branches}
        for _, _, opts, _, i in g["picks"]:
            if i in taken:
                for k, t in opts:
                    if k == 17:
                        known[role][t].add(s)

    for _, role, s, path in paths():
        count(role, s, path)
    for role, s, _, path in extension():
        count(role, s, path)
    return known


def verify(directory, roots=None):
    for k in ROLES:
        for s in OPENINGS:
            stem = f"{k}-{s}"
            if roots is not None and stem not in roots:
                continue
            main, *branches = read(directory / (stem + ".gz"))
            if "fork" in main:
                raise ValueError("forced prefix")
            if roots is not None:
                parent, *old = read(PILOT / "new" / (stem + ".gz"))
                if parent != main or any(b["fork"][0] == roots[stem] for b in old):
                    raise ValueError("different prefix or duplicate root")
            if not main["picks"] and not branches and roots is None:
                continue
            idx = roots[stem] if roots is not None else branches[0]["fork"][0]
            act, _, offers, _, _ = next(r for r in main["picks"] if r[4] == idx)
            n = len(offers)
            if [x["fork"] for x in branches] != [[idx, act, 0, a, n] for a in range(n)]:
                raise ValueError("missing legal alternative")


def schedule():
    known = coverage()
    rows = {}
    roots = {}

    def hist(seen):
        return [sum(len(v) >= i for v in seen.values()) for i in range(1, 6)]

    for k in ROLES:
        changes = {}
        candidates = {}
        changes["initial"] = hist(known[k])
        for s in OPENINGS:
            g, *branches = read(PILOT / "new" / f"{k}-{s}.gz")
            used = {x["fork"][0] for x in branches}
            for _, _, opts, _, i in g["picks"]:
                cards = {t for kind, t in opts if kind == 17}
                if i in used:
                    for t in cards:
                        known[k][t].add(s)
                elif len(opts) > 1:
                    candidates[s, i] = cards
        changes["uniform"] = hist(known[k])
        selected, after = choose(known[k], candidates, 16, (0, 1, 2, 3, 4))
        roots.update({f"{k}-{s}": i for s, i in selected.items()})
        changes.update(covered=hist(after), added=len(selected))
        rows[k] = changes
    return roots, rows


def run(jobs):
    validate()
    start = actors("collect")
    first = PILOT / "new"
    collect(first, start[:2], OPENINGS, "sweep", jobs, draft=start[2])
    check(first, start, OPENINGS, "sweep")
    verify(first)
    roots, report = schedule()
    print("planned", report, flush=True)
    second = PILOT / "extra"
    collect(
        second,
        start[:2],
        OPENINGS,
        "sweep",
        jobs,
        draft=start[2],
        roots=roots,
        sparse=True,
    )
    verify(second, roots)
    (PILOT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print("completed", report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=5)
    run(cli.parse_args().jobs)
