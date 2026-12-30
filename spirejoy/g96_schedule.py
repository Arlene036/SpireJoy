"""Matched curriculum order with each new state used exactly once per arm."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g87_schedule import FROZEN, curriculum, entrance, read
from g96_play import TEST
from g96_reach import CACHE, rank, run
from v8_collect import digest

NEW = ("mixed", "full")
INFO = Path("results/graph96-reach.json")


def planfile(k):
    if k not in NEW:
        raise ValueError(k)
    return Path(f"results/graph96-{k}-plan.json.gz")


def positions(row):
    b = row["best"]
    actions = b["actions"]

    def act(j):
        return next(a for m, a, *_ in reversed(b["gates"]) if m <= j)

    picks = [i for i, (t, _, n) in enumerate(actions) if t == 10 and n > 1]
    end = [i for i, (t, _, n) in enumerate(actions) if t in (1, 2) and n > 1]
    last = next(
        j for j, a, _, f, _ in reversed(b["gates"]) if f is not None and j <= end[-1]
    )
    choices = [x for x in end if x >= last]
    if len(picks) < 2:
        raise ValueError("no drafts")
    return [
        (
            row["hero"],
            row["opening"],
            "lead2" if index == 2 else {1: "early", 2: "middle", 3: "late"}[act(j)],
            actions[:j],
            "1,2" if index == 2 else "10",
        )
        for index, j in enumerate([*picks[-2:], choices[-min(len(choices), 8)]])
    ]


def signature(i, h):
    return tuple(
        (slot - i - 3 * HEROES.index(h)) % 8 < 1 + i // 16 for slot in range(5, 8)
    )


def shuffled(h):
    groups = defaultdict(list)
    for i in range(64):
        groups[signature(i, h)].append(i)
    result = list(range(64))
    rng = Random(96026 + HEROES.index(h))
    for group in groups.values():
        perm = group.copy()
        rng.shuffle(perm)
        for i, j in zip(group, perm, strict=True):
            result[i] = j
    return result


def select(rows, base):
    plans = {k: curriculum() for k in NEW}
    stats = {}
    for h in HEROES:
        pool = sorted(
            [x for x in rows if x["hero"] == h],
            key=lambda r: rank(r["best"]),
            reverse=True,
        )
        if len(pool) != 64:
            raise ValueError(h)
        used = {r["opening"] for r in pool}
        pos = list(map(positions, pool))
        # Rotate within depth blocks to avoid two roots from the same run per step.
        triples = [
            [pos[8 * (i // 8) + (i + j) % 8][j] for j in range(3)] for i in range(64)
        ]
        order = shuffled(h)
        skip = {
            x[1] for b in plans["full"][64:] for x in b if x[0] == h and x[2] == "lead1"
        }
        backups = iter(
            (r["opening"], r["actions"][:at])
            for r in base
            if r["hero"] == h
            and r["opening"] not in used | skip
            and (at := entrance(r, 1)) is not None
        )
        d = Counter(r[2] for g in triples for r in g[:2])
        stats[h] = {
            "starts": len(used),
            "attempts": sum(len(r["history"]) for r in pool),
            "caps": sum(z[3] for r in pool for z in r["history"]),
            "wins": sum(x["best"]["won"] for x in pool),
            "before": sum(x["initial"][1] == 3 for x in pool),
            "after": sum(x["best"]["gates"][-1][1] == 3 for x in pool),
            "final": sum(
                any(
                    a == 3 and room == "boss" for _, a, _, _, room in x["best"]["gates"]
                )
                for x in pool
            ),
            "draft": d,
            "shuffled": sum(i != j for i, j in enumerate(order)),
            "depth": {},
            "replaced": 0,
        }
        for i in range(64):
            substitute = None
            for k, j in (("full", i), ("mixed", order[i])):
                if signature(i, h) != signature(j, h):
                    raise ValueError("raw mismatch")
                offset = 8 * HEROES.index(h)
                group = plans[k][64 + i]
                lead = group[offset + 2]
                if lead[1] in used:
                    if substitute is None:
                        substitute = next(backups)
                        stats[h]["replaced"] += 1
                    lead[1], lead[3] = substitute
                group[offset + 5 : offset + 8] = triples[j]
                sub = group[offset : offset + 8]
                if len({q[1] for q in sub}) != 8 or not all(q[0] == h for q in sub):
                    raise ValueError("opening conflict")
        for k in NEW:
            stats[h]["depth"][k] = [
                sum(
                    x[2] == "late"
                    for group in plans[k][i : i + 16]
                    for x in group
                    if x[0] == h
                )
                for i in range(64, 128, 16)
            ]
    a, b = [
        Counter(
            (x[0], x[1], x[2], len(x[3]), x[4]) for group in plan[64:] for x in group
        )
        for plan in plans.values()
    ]
    if a != b or set(TEST).intersection(x[1] for x in a):
        raise ValueError("schedule difference or contamination")
    return plans, stats


def build():
    plans, stats = select(run(), read())
    for k, plan in plans.items():
        planfile(k).write_bytes(gzip.compress(encode(plan).encode(), mtime=0))
    INFO.write_text(
        encode(
            {
                "source": digest(Path(__file__)),
                "mine": digest(CACHE),
                "origin": digest(FROZEN),
                "plans": {k: digest(planfile(k)) for k in NEW},
                "stats": stats,
            }
        )
        + "\n"
    )
    print(stats)


def planned(k):
    report = json.loads(INFO.read_text())
    if not all(
        digest(f) == s
        for f, s in (
            (Path(__file__), report["source"]),
            (CACHE, report["mine"]),
            (FROZEN, report["origin"]),
            (planfile(k), report["plans"][k]),
        )
    ):
        raise ValueError("schedule drift")
    return json.loads(gzip.decompress(planfile(k).read_bytes()))


if __name__ == "__main__":
    build()
