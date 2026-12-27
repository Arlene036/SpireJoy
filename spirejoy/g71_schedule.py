"""Matched mid-game transfer. One distinct opening for each second-act restart per hero."""

import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g62_schedule import stamp
from g64_schedule import get
from g70_schedule import schedule as previous
from g71_play import BASE, PRE, STEPS, TEST
from v8_collect import digest

PLAN = BASE / "plan.json"
RECORD = Path("results/graph71-training.json")
FRESH = 182100000


def assemble(old, pool):
    plan = old[:PRE]
    rng = Random(710001)
    available = {}
    for h in HEROES:
        for kind in ("second", "fight"):
            available[h, kind] = sorted(pool[h, kind])
            rng.shuffle(available[h, kind])
    used = {(h, s) for batch in old for h, s, *_ in batch}

    def take(h, k):
        while available[h, k]:
            s = available[h, k].pop()
            if (h, s) in used:
                continue
            used.add((h, s))
            return (
                h,
                s,
                k,
                rng.choice(pool[h, k][s]),
                "10" if k == "second" else "1,2",
            )
        raise ValueError("not enough independent starts")

    for i, b in enumerate(old[PRE:]):
        batch = []
        for h in HEROES:
            (entry,) = [t for t in b if t[0] == h and t[2] == "entry"]
            batch.extend(
                [entry, take(h, "fight"), take(h, "second"), take(h, "second")]
            )
            batch.extend(
                (h, FRESH + i * 4 + j, "new", [], "1,2" if j == 0 else "10")
                for j in range(4)
            )
        plan.append(batch)
    validate(plan)
    return plan


def validate(plan):
    if len(plan) != STEPS or any(len(b) != 16 for b in plan):
        raise ValueError("incorrect budget")
    if any(
        s in TEST or 182700000 <= s < 182700128 or 182900000 <= s < 182900006
        for b in plan
        for _, s, *_ in b
    ):
        raise ValueError("held-out opening")
    for h in HEROES:
        separate = [
            s for b in plan[PRE:] for hh, s, k, p, f in b if h == hh and k != "entry"
        ]
        if len(set(separate)) != (STEPS - PRE) * 7:
            raise ValueError("repeated non-boss opening")


def prepare():
    BASE.mkdir(exist_ok=True, parents=True)
    old = previous()
    plan = assemble(old, get())
    record = {
        "generator": digest(Path(__file__)),
        "schedule": stamp(plan),
        "parent": stamp(old),
        "openings": {
            h: {
                k: len(
                    {
                        s
                        for b in plan[PRE:]
                        for hh, s, t, p, _ in b
                        if hh == h and k == t
                    }
                )
                for k in ("entry", "fight", "second", "new")
            }
            for h in HEROES
        },
    }
    for p, value in ((PLAN, plan), (RECORD, record)):
        if p.exists() and json.loads(p.read_text()) != json.loads(encode(value)):
            raise ValueError("changed schedule")
        p.write_text(encode(value) + "\n")
    print(record)


def schedule():
    plan = json.loads(PLAN.read_text())
    validate(plan)
    rec = json.loads(RECORD.read_text())
    if rec["schedule"] != stamp(plan) or rec["generator"] != digest(Path(__file__)):
        raise ValueError("unsealed restarts")
    return plan


if __name__ == "__main__":
    prepare()
