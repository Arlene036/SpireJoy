"""Play frozen second-act openings with matched randomness, grouping repeats per opening."""

import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import HEROES, identity
from g33_fixed import interval
from g39_play import collect
from g40_bank import bank
from g40_design import HOLD, PRE, STEPS
from g40_eval import POLICIES, STREAM, lock, read
from g40_late import run
from g40_report import save

ARMS = ("pre", "course", "flat", "fork", "late")
SAMPLES = range(701, 705)
COLS = ("won", "acts", "cleared", "floor", "joy")


def check(job):
    hero, s = job
    _, orig = collect(PRE, hero, s, STREAM)
    rec, _, actual = run((PRE, hero, s, 0, None))
    if actual.pop("boundary") != rec["cut"] or actual != orig:
        raise ValueError("actor handoff changed episode")
    return True


def play(job):
    k, h, s, t = job
    r, _, g = run((POLICIES[k], h, s, t, None))
    if r["cap"]:
        raise ValueError("incomplete suffix")
    return (
        k,
        (
            r["cut"],
            [m for m in g["picks"] if m[0] == 1],
            {a: b for a, b in g["bosses"].items() if b["act"] == 1},
        ),
        r,
    )


def stats(rows):
    def avg(k, col):
        return sum(v[col] for v in rows[k]) / len(SAMPLES)

    return {k: {col: avg(k, col) for col in COLS} for k in ARMS}


def summarize(data):
    return {
        "openings": len(data),
        "attempts": len(data) * len(SAMPLES),
        "arms": {k: {c: interval([r[k][c] for r in data]) for c in COLS} for k in ARMS},
        "paired": {
            k + "-" + q: {c: interval([r[k][c] - r[q][c] for r in data]) for c in COLS}
            for k, q in (("late", "fork"), ("late", "pre"), ("fork", "flat"))
        },
    }


def main(n):
    locks = {k: lock(k) for k in ARMS}
    pool = bank()
    seen = {s for a in pool.values() for s in a[:-HOLD][:STEPS]}
    unseen = {
        h: [r["opening"] for r in read("pre", True)[h] if r["act1"] and not r["cap"]][
            :HOLD
        ]
        for h in HEROES
    }
    result = {"locks": locks, "repeats": len(SAMPLES)}
    with ThreadPoolExecutor(n) as workers:
        for h in HEROES:
            result[h] = {}
            for label, starts in (
                ("reserved", pool[h][-HOLD:]),
                ("replication", unseen[h]),
            ):
                if not starts or not all(workers.map(check, [(h, s) for s in starts])):
                    raise ValueError("failed control")
                full = []
                unique = []
                for s in starts:
                    prefix = None
                    rows = {k: [] for k in ARMS}
                    for k, first, r in workers.map(
                        play, [(k, h, s, t) for k in ARMS for t in SAMPLES]
                    ):
                        if prefix is not None and first != prefix:
                            raise ValueError("prefix changed")
                        prefix = first
                        rows[k].append(r)
                    full.append(stats(rows))
                    if s not in seen:
                        unique.append(full[-1])
                result[h][label] = summarize(full)
                if len(unique) != len(full):
                    result[h][label + "_unseen_both_heroes"] = summarize(unique)
                print(h, label, len(full), len(unique), flush=True)
    if locks != {k: lock(k) for k in ARMS} or identity(PRE) != locks["pre"]["model"]:
        raise ValueError("policy changed")
    save("-exam", result)


if __name__ == "__main__":
    main(int(sys.argv[1]))
