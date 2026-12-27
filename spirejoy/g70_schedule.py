"""Use solved self-play histories only as restart states. No forced action is trained."""

import json
from pathlib import Path

from g26_eval import HEROES, encode
from g62_schedule import stamp
from g69_schedule import schedule as previous
from g70_play import BASE, PRE, STEPS, TEST
from v8_collect import digest

PLAN = BASE / "plan.json"
RECORD = Path("results/graph70-training.json")


def assemble(old):
    plan = old[:PRE]
    entries = {h: {} for h in HEROES}
    for b in old[PRE:]:
        for h, s, k, p, _ in b:
            if k == "entry":
                variants = entries[h].setdefault(s, [])
                if p not in variants:
                    variants.append(p)
    for i in range(STEPS - PRE):
        batch = []
        for h in HEROES:
            keys = sorted(entries[h])
            cycle, j = divmod(i, len(keys))
            s = keys[j]
            choices = entries[h][s]
            p = choices[cycle % len(choices)]
            eligible = [l for l, (t, a, n) in enumerate(p) if t == 10 and n > 1]
            depth = 2 + (cycle // len(choices)) % 3
            batch.extend(
                [
                    (h, s, "entry", p, "1,2"),
                    (h, s, "last", p[: eligible[-1]], "10"),
                    (h, s, "earlier", p[: eligible[-depth]], "10"),
                ]
            )
            (fight,) = [t for t in old[PRE + i] if t[0] == h and t[2] == "fight"]
            batch.append(fight)
            for j in range(4):
                batch.append(
                    (h, 180100000 + 4 * i + j, "new", [], "1,2" if j == 1 else "10")
                )
        plan.append(batch)
    if any(
        s in TEST or 180010000 <= s < 180010160 for batch in plan for _, s, *_ in batch
    ):
        raise ValueError("development or test leakage")
    return plan


def prepare():
    old = previous()
    plan = assemble(old)
    report = {
        "schedule": stamp(plan),
        "parent": stamp(old),
        "generator": digest(Path(__file__)),
        "openings": {
            h: {
                kind: len(
                    {
                        s
                        for batch in plan[PRE:]
                        for hh, s, k, p, _ in batch
                        if hh == h and k == kind
                    }
                )
                for kind in ("entry", "last", "earlier", "fight", "new")
            }
            for h in HEROES
        },
    }
    for path, value in ((PLAN, plan), (RECORD, report)):
        if path.exists() and json.loads(path.read_text()) != json.loads(encode(value)):
            raise ValueError("changed schedule")
        path.write_text(encode(value) + "\n")
    print(report)


def schedule():
    plan = json.loads(PLAN.read_text())
    record = json.loads(RECORD.read_text())
    if (
        len(plan) != STEPS
        or stamp(plan) != record["schedule"]
        or digest(Path(__file__)) != record["generator"]
    ):
        raise ValueError("unsealed training schedule")
    return plan


if __name__ == "__main__":
    prepare()
