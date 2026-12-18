"""Follow matched policies to their first different draft and track both continuations."""

import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from g6_run import graph
from g9_collect import ROLES, read, write
from g9_use import evidence, linked
from g10_run import ARMS, OUT, TEST
from kg_report import Pulse, mesh_observe, strip, thin

DEST = Path("results/graph10-pairs.json")
PAIRS = [
    ("early", "cut"),
    ("strong", "strongcut"),
    ("boost", "cut"),
    ("early", "off"),
    ("strong", "strongoff"),
    ("strongcut", "strongoff"),
    ("cut", "off"),
]


def first_change(a, b):
    for j, (p, q) in enumerate(zip(a["picks"], b["picks"], strict=False)):
        pa, pb = a["kg"][j], b["kg"][j]
        if (
            p[:3] != q[:3]
            or p[4:] != q[4:]
            or pa[:2] != pb[:2]
            or pa[3] != pb[3]
            or pa[4] != pb[4]
        ):
            raise ValueError("different state before first intervention")
        if p[3] != q[3]:
            return j
    if a["picks"] != b["picks"] or {k: v for k, v in a.items() if k != "kg"} != {
        k: v for k, v in b.items() if k != "kg"
    }:
        raise ValueError("outcome changed without a draft change")
    return None


def path(g, j, catalog, paid):
    _, _, offers, c, _ = g["picks"][j]
    kind, vid = offers[c]
    name = catalog["targets"].get(str(vid)) if kind == 17 else None
    pairs = linked(g["kg"][j][1], name, catalog["sources"])
    return (kind == 18, bool(pairs), bool(pairs & paid))


def compare(a, b, flags_a, flags_b, catalog):
    j = first_change(a, b)
    counts = Counter(starts=1)
    if j is None:
        return counts
    sa, la, pa = path(a, j, catalog, flags_a[1])
    sb, lb, pb = path(b, j, catalog, flags_b[1])
    counts.update(
        changed=1,
        card_card=int(not sa and not sb),
        skip_card=int(sb and not sa),
        card_skip=int(sa and not sb),
        linked_on=int(la),
        linked_off=int(lb),
        paid_on=int(pa),
        paid_off=int(pb),
    )
    for field, x, y in [("win", a["won"], b["won"]), ("high", flags_a[0], flags_b[0])]:
        counts[field + "_only_on"] += int(x and not y)
        counts[field + "_only_off"] += int(y and not x)
        counts[field + "_both"] += int(x and y)
    z = np.array(b["kg"][j][-1])
    counts["high_margin"] += int(z.max() - np.partition(z, -2)[-2] >= 3.0)
    counts["act" + str(a["picks"][j][0])] += 1
    return counts


def load(h, s, k, scorer):
    p = OUT / k / f"{h}-{s}.gz"
    if "--follow" in sys.argv:
        for _ in range(7200):
            if p.exists():
                break
            time.sleep(1)
    (g,) = read(p)
    paid = set()
    high = False
    if g["won"]:
        clean = {k: v for k, v in g.items() if k != "kg"}
        high = (
            scorer.target(thin(mesh_observe.strip(strip(clean))))
            >= scorer.reference["cut"]
        )
        for b in g["bosses"].values():
            paid.update(evidence(b)[2])
    return g, (high, paid)


def main():
    stats = {on + "-" + off: {h: Counter() for h in ROLES} for on, off in PAIRS}
    catalog = graph()
    for i, s in enumerate(TEST):
        for h in ROLES:
            entry = lru_cache(None)(load)
            scorer = Pulse(h)
            for on, off in PAIRS:
                if ARMS[on] != ARMS[off]:
                    raise ValueError("different policies")
                a, x = entry(h, s, on, scorer)
                b, y = entry(h, s, off, scorer)
                stats[on + "-" + off][h].update(compare(a, b, x, y, catalog))
        print(i + 1, flush=True)
    write(DEST, stats)


if __name__ == "__main__":
    main()
