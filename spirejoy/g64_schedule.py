"""Replay only choices strictly before the curriculum cut."""

from collections import defaultdict
from random import Random

from g26_eval import HEROES
from g62_expand import begin, bosses
from g62_front import original, verify
from g62_widen import data as old
from g63_front import data
from g64_policy import FRESH, REGIMES, STEPS


def buckets(rows, final):
    pools = defaultdict(lambda: defaultdict(list))

    def add(r, k, j):
        if not 0 < j < len(r["actions"]):
            raise ValueError("invalid prefix")
        v = r["actions"][:j]
        dest = pools[r["hero"], k][r["opening"]]
        if v not in dest:
            dest.append(v)

    for r in rows + final:
        a = r["actions"]
        if not a:
            continue
        drafts = [i for i, (t, _, n) in enumerate(a) if t == 10 and n > 1]
        if r["won"] and len(drafts) >= 2:
            add(r, "near", drafts[-1])
            if "start" in r or ("gates" in r and len(bosses(r)) == 2):
                cut = r["start"] if "start" in r else bosses(r)[1]
                add(r, "entry", cut)
                add(r, "inside", (cut + len(a)) // 2)
            add(r, "prior", drafts[-2])
        if "gates" in r and bosses(r) and drafts:
            add(r, "late", drafts[-1])
        if r.get("act", 0) >= 2:
            lo = begin(r, 2)
            hi = begin(r, 3) if r["act"] == 3 else len(a)
            d = [i for i in drafts if lo <= i < hi]
            if d:
                add(r, "second", d[-1])
            b = [i for i in range(lo, hi) if a[i][0] in (1, 2) and a[i][2] > 1]
            if b:
                add(r, "fight", b[len(b) // 2])
    return pools


def get():
    src = original()
    more, last = old()
    start, third, final = data()
    return buckets(src + more + start + third, verify(src) + last + final)


def schedule(pools):
    rng = Random(64000)
    keys = {}
    for key in sorted(pools):
        values = sorted(pools[key])
        rng.shuffle(values)
        keys[key] = values

    def choose(h, k, n):
        a = keys[h, k]
        s = a[n % len(a)]
        pool = pools[h, k][s]
        return s, pool[(n // len(a)) % len(pool)]

    plan = []
    for i in range(STEPS):
        batch = []
        for h in HEROES:
            for j, k in enumerate(
                (
                    ("near", "prior")[i % 2],
                    ("inside", "entry")[i % 2],
                    ("late", "second")[i % 2],
                    "fight",
                    "new",
                    "new",
                    "new",
                    "new",
                )
            ):
                s, cut = (
                    choose(h, k, i if j == 3 else i // 2)
                    if j < 4
                    else (FRESH + 4 * i + j - 4, [])
                )
                fork = ("10", "1,2", "10", "1,2", "1,2", None, "10", None)[j]
                batch.append((h, s, k, cut, fork))
        plan.append(batch)
    return plan


def tasks(arm, folder, plan, i):
    if arm not in REGIMES or not 0 <= i < STEPS:
        raise ValueError(arm)
    return [
        (
            folder,
            h,
            s,
            64000 + 32 * i + 2 * j + u,
            cut,
            fork if not u else None,
            k,
            *REGIMES[arm],
        )
        for j, (h, s, k, cut, fork) in enumerate(plan[i])
        for u in (0, 1)
    ]
