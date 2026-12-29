"""Substitute two combat slots in a frozen curriculum. No outcome filters."""

import gzip
import json
from pathlib import Path

from g26_eval import HEROES, encode
from g82_schedule import PLAN
from g86_bank import BANK, read
from g87_play import PRE, STEPS, TEST
from v8_collect import digest

FROZEN = Path("results/graph87-plan.json.gz")
INDEX = Path("results/graph87-bank.json")


def entrance(r, act, monster=False):
    """Condition on reaching this decision, never on an action or outcome after it."""
    left = 3 if monster else 1
    name = "monster" if monster else "elite"
    gates, actions = r["gates"], r["actions"]
    for pos, (j, a, _, fight, room) in enumerate(gates):
        if a != act or fight is None or room != name:
            continue
        left -= 1
        if left:
            continue
        end = gates[pos + 1][0] if pos + 1 < len(gates) else len(actions)
        count = 0
        for q in range(j, end):
            if actions[q][0] in (1, 2) and actions[q][2] > 1:
                count += 1
                if count == 7:
                    return q
        break
    return None


def choose(rows):
    taken = set()

    def group(a, monster, n):
        out = []
        for r in rows:
            s = r["opening"]
            if s in taken or (at := entrance(r, a, monster)) is None:
                continue
            taken.add(s)
            out.append((s, r["actions"][:at]))
            if len(out) == n:
                return out
        raise ValueError("not enough independent starts")

    half = (STEPS - PRE) // 2
    x, y = group(2, False, half), group(2, True, half)
    return {
        1: group(1, False, half * 2),
        2: [q for pair in zip(x, y, strict=True) for q in pair],
    }


def build():
    rows = read()
    plan = json.loads(PLAN.read_text())
    stats = {}
    for h in HEROES:
        pool = [r for r in rows if r["hero"] == h]
        sets = choose(pool)
        stats[h] = {
            "openings": len(pool),
            "eligible": [sum(entrance(r, a) is not None for r in pool) for a in (1, 2)],
            "distinct": len({s for g in sets.values() for s, _ in g}),
            "third_monster": sum(entrance(r, 2, True) is not None for r in pool),
            "caps": sum(r["cap"] for r in pool),
        }
        for i, group in enumerate(plan[PRE:]):
            for act in (1, 2):
                (entry,) = [x for x in group if x[0] == h and x[2] == "lead" + str(act)]
                entry[1], entry[3] = sets[act][i]
    if set(TEST).intersection(r[1] for g in plan for r in g):
        raise ValueError("evaluation contamination")
    FROZEN.write_bytes(gzip.compress(encode(plan).encode(), mtime=0))
    details = {
        "heroes": stats,
        "files": {
            str(p): digest(p)
            for p in (FROZEN, PLAN, BANK, Path("g87_schedule.py"), Path("g86_bank.py"))
        },
    }
    INDEX.write_text(encode(details) + "\n")
    print(stats)


def curriculum():
    if digest(FROZEN) != json.loads(INDEX.read_text())["files"][str(FROZEN)]:
        raise ValueError("schedule changed")
    return json.loads(gzip.decompress(FROZEN.read_bytes()))


if __name__ == "__main__":
    build()
