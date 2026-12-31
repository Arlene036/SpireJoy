"""Paired late-to-early versus permuted curricula on self-generated decision states."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from unittest.mock import patch

import g97_joint as joint
import g102_train as trainer
from g26_eval import HEROES
from g102_schedule import schedule as original
from g105_bank import BASE, INDEX, TEST, train
from g105_bank import jobs as openings
from g105_frontier import group, path
from g105_pivot import PIVOTS
from g105_pivot import read as pilots
from v8_collect import digest

NEW = ("shuffled", "full")
CHANGED = ("lead2", "late")
base_jobs = joint.jobs
base_sources = trainer.sources
base_route = trainer.route


def positions(r, act, kind):
    """Look up actual legal action menus including both final bosses."""
    a, gates = r["actions"], r["gates"]
    for i, (start, now, _, _, room) in enumerate(gates):
        if now != act:
            continue
        stop = gates[i + 1][0] if i + 1 < len(gates) else len(a)
        for j in range(start, stop):
            if a[j][2] < 2:
                continue
            if (
                kind == "late"
                and a[j][0] == 10
                or kind == "lead2"
                and room
                and a[j][0] in (1, 2)
            ):
                yield j


def choose(rows, kind, split):
    """Four blocks. Prioritize viable finishes but never replay a target decision."""
    selected = []
    seen = set()
    for phase in range(4):
        pool = []
        for s, r in rows.items():
            act = 2 if phase == 3 and kind == "lead2" else 3
            ix = list(positions(r, act, kind))
            if not ix:
                continue
            if kind == "late":
                ix.reverse()
                start = min(len(ix) - 1, phase * len(ix) // 4)
                order = ix[start:] + ix[:start][::-1]
            elif phase == 0:
                order = ix[::-1]
            elif phase == 1:
                order = ix[len(ix) * 2 // 3 :]
            elif phase == 2:
                order = ix[: max(1, len(ix) // 3)]
            else:
                order = ix[len(ix) // 2 :]
            for j, t in enumerate(order):
                if (s, t) not in seen:
                    pool.append((s, t, j))
        used = Counter()
        for _ in range(6):
            available = [
                (s, t, j) for s, t, j in pool if (s, t) not in seen and used[s] < 2
            ]
            if not available:
                raise ValueError(("insufficient menus", kind, phase))

            def priority(p, phase=phase, used=used):
                s, t, j = p
                r = rows[s]
                # Only the first block prefers a second position from won games.
                return (
                    -(split.get((s, t), 0) if phase == 0 and kind == "lead2" else 0),
                    -(r["won"] if phase == 0 else 0),
                    used[s],
                    j,
                    -r["acts"] if phase < 2 else 0,
                    -r["floor"] if phase < 2 else 0,
                    s,
                )

            s, t, _ = min(available, key=priority)
            used[s] += 1
            selected.append((s, rows[s]["actions"][:t]))
            seen.add((s, t))
    return selected


def raw_flags(plan):
    flags = defaultdict(dict)
    for i in range(104, 128):
        for _, h, _, _, _, _, kind, mode, _ in base_jobs(None, plan, i)[::2]:
            if kind in CHANGED:
                flags[h, kind][i] = mode
    return flags


def mapping(plan, k):
    if k not in NEW:
        raise ValueError(k)
    rng = Random(105004)
    result = {}
    for (h, kind), values in raw_flags(plan).items():
        for mode in ("block", "raw"):
            ix = [j for j, v in values.items() if v == mode]
            perm = ix.copy()
            if k == "shuffled":
                rng.shuffle(perm)
            for i, j in zip(ix, perm, strict=True):
                result[h, kind, i] = j
    return result


def schedule(k):
    plan = original("full")
    if k == "control":
        return plan
    order = mapping(plan, k)
    split = {(s, at): m for _, s, at, _, _, _, m, cap in pilots() if not cap}
    rows = group("new") + group("legacy")
    held = {s for _, s in openings() if not train(s)} | set(TEST)
    for h in HEROES:
        paths = {r["opening"]: r["best"] for r in rows if r["hero"] == h}
        for kind in CHANGED:
            points = choose(paths, kind, split)
            for i, b in enumerate(plan[104:], 104):
                (v,) = [m for m in b if (m[0], m[2]) == (h, kind)]
                v[1], v[3] = points[order[h, kind, i] - 104]
    for batch in plan[104:]:
        if len({(h, s, len(a)) for h, s, _, a, _ in batch}) != 16 or held.intersection(
            r[1] for r in batch
        ):
            raise ValueError("duplicate or held start")
    return plan


def make_jobs(k, plan):
    order = mapping(plan, k)

    def jobs(folder, actual, i):
        out = []
        for q in base_jobs(folder, actual, i):
            _, h, _, stream, _, _, kind, _, _ = q
            # Preserve the policy stream attached to each state across both arms.
            delta = order.get((h, kind, i), i) - i
            out.append((*q[:3], stream + 32 * delta, *q[4:]))
        return out

    return jobs


def sources(k):
    files = base_sources("full")
    return files | {
        str(f): digest(Path(f))
        for f in (
            "GRAPH105_PLAN.md",
            "g105_bank.py",
            "g105_frontier.py",
            "g105_train.py",
            "g105_pivot.py",
            PIVOTS,
            INDEX,
            path("new"),
            path("legacy"),
        )
    }


def fit(k, n):
    plan = schedule(k)
    with (
        patch.multiple(
            trainer,
            BASE=BASE,
            TEST=TEST,
            NEW=NEW,
            route=lambda e, _: base_route(e, "full"),
            schedule=lambda _: plan,
            sources=sources,
        ),
        patch.object(joint, "jobs", make_jobs(k, plan)),
    ):
        trainer.run(k, n)


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
