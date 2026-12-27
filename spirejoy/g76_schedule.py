"""Training-only curriculum and disjoint diagnostic boss starts from scratch games."""

import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g64_schedule import data, old, original
from g75_play import schedule

BASE = Path("runs/g76")
PLAN = BASE / "plan.json"
HOLD = BASE / "exam.json"
PRE, STEPS = 64, 96
TRAIN_COUNT, HOLD_COUNT = 32, 128


def starts(row):
    a = row["actions"]
    gates = row.get("gates", [])
    for index, (j, act, _, _, room) in enumerate(gates):
        if act not in (1, 2) or room != "boss":
            continue
        end = gates[index + 1][0] if index + 1 < len(gates) else len(a)
        first = next(
            (i for i in range(j, end) if a[i][0] in (1, 2) and a[i][2] > 1), None
        )
        if first is not None:
            yield act, a[:first]


def make():
    plan = schedule()
    excluded = {s for b in plan for _, s, *_ in b}
    pool = {(h, t): {} for h in HEROES for t in (1, 2)}
    start, third, _ = data()
    for r in original() + old()[0] + start + third:
        s = r["opening"]
        if s in excluded or not r["actions"]:
            continue
        for t, cut in starts(r):
            pool[r["hero"], t].setdefault(s, cut)
    rng = Random(76001)
    exam = []
    counts = {}
    for h in HEROES:
        for t in (2, 1):
            cells = pool[h, t]
            ids = sorted(set(cells) - excluded)
            counts[h + str(t)] = len(ids)
            rng.shuffle(ids)
            if len(ids) < TRAIN_COUNT + HOLD_COUNT:
                raise ValueError(("insufficient independent sources", counts))
            for i, s in enumerate(ids[: TRAIN_COUNT + HOLD_COUNT]):
                excluded.add(s)
                cut = cells[s]
                if not cut or s >= 192000000:
                    raise ValueError("bad cut")
                k = "fight" if t == 2 else "entry"
                row = [h, s, k, cut, "1,2"]
                if i < TRAIN_COUNT:
                    b = plan[PRE + i]
                    (j,) = [j for j, x in enumerate(b) if x[0] == h and x[2] == k]
                    b[j] = row
                else:
                    exam.append(row)
    return plan, exam, counts


def prepare():
    plan, exam, counts = make()
    BASE.mkdir(exist_ok=True)
    for target, z in ((PLAN, plan), (HOLD, exam)):
        if target.exists() and target.read_text() != encode(z):
            raise ValueError("schedule drift")
        target.write_text(encode(z))
    (BASE / "boost.json").write_bytes(Path("runs/g75/boost.json").read_bytes())
    print(counts, len(exam))


def curriculum(name):
    return json.loads(PLAN.read_text())


if __name__ == "__main__":
    prepare()
