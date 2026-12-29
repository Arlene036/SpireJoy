"""Substitute third-act forks. The training examples begin after the prefix."""

import gzip
import json
from collections import Counter
from pathlib import Path

from g26_eval import HEROES, encode
from g87_schedule import FROZEN, curriculum
from g92_reach import OUT, mine
from v8_collect import digest

PLAN = Path("results/graph92-plan.json.gz")
INFO = Path("results/graph92-reach.json")


def positions(x):
    """Last two draft menus in Act 3, plus a set of late boss decisions."""
    a = x["actions"]
    start = next((j for j, act, *_ in x["gates"] if act == 3), None)
    fights = [j for j, act, _, _, room in x["gates"] if act == 3 and room == "boss"]
    if start is None or not fights:
        return [], []
    draft = [i for i in range(start, fights[0]) if a[i][0] == 10 and a[i][2] > 1]
    combat = [i for i in range(fights[-1], len(a)) if a[i][0] in (1, 2) and a[i][2] > 1]
    return draft[-2:], [
        combat[j]
        for j in dict.fromkeys((0, len(combat) // 2, max(0, len(combat) - 8)))
        if combat
    ]


def select(rows, plan):
    stats = {}
    for h in HEROES:
        roots = [r for r in rows if r["hero"] == h]
        buckets = {}
        for r in roots:
            d, c = positions(r["best"])
            if d and c:
                buckets[r["opening"]] = (r["best"], d, c)
        if len(buckets) < 2:
            raise ValueError("insufficient final encounters")
        order = sorted(
            buckets, key=lambda s: (-buckets[s][0]["won"], -buckets[s][0]["acts"], s)
        )
        stats[h] = {
            "roots": len(roots),
            "trials": sum(len(r["history"]) for r in roots),
            "before": sum(r["initial"][0] for r in roots),
            "after": sum(x["best"]["won"] for x in roots),
            "final_boss": len(order),
            "draft": Counter(),
            "lead": Counter(),
        }
        for i, batch in enumerate(plan[64:]):
            for src in ("late", "lead2"):
                (slot,) = [r for r in batch if r[0] == h and r[2] == src]
                candidates = [
                    s for s in order if all(q is slot or q[1] != s for q in batch)
                ]
                if not candidates:
                    raise ValueError("cannot isolate openings")
                # Half of the attempts cycle over the deepest quarter. No action is inspected.
                high = candidates[: max(1, (len(candidates) + 3) // 4)]
                group = high if i % 2 == 0 else candidates
                s = group[(i // 2) % len(group)]
                b, d, c = buckets[s]
                positions92 = d if src == "late" else c
                tag = "draft" if src == "late" else "lead"
                counts = stats[h][tag]
                at = positions92[-1 - (counts[s] % len(positions92))]
                counts[s] += 1
                slot[1] = s
                slot[3] = b["actions"][:at]
    return stats


def build():
    plan = curriculum()
    stats = select(mine(), plan)
    PLAN.write_bytes(gzip.compress(encode(plan).encode(), mtime=0))
    report = {
        "source": digest(Path(__file__)),
        "mine": digest(OUT),
        "origin": digest(FROZEN),
        "plan": digest(PLAN),
        "stats": stats,
    }
    INFO.write_text(encode(report) + "\n")
    print(stats)


def planned():
    report = json.loads(INFO.read_text())
    if not all(
        digest(f) == report[k]
        for f, k in (
            (Path(__file__), "source"),
            (OUT, "mine"),
            (FROZEN, "origin"),
            (PLAN, "plan"),
        )
    ):
        raise ValueError("training start mismatch")
    return json.loads(gzip.decompress(PLAN.read_bytes()))


if __name__ == "__main__":
    build()
