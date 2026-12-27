"""Earlier prefixes of exactly the same self-play runs. Keep seed and fork budgets fixed."""

import json
from pathlib import Path

from g26_eval import HEROES, encode
from g62_schedule import stamp
from g64_schedule import begin, data, old, original
from g71_schedule import schedule as previous
from g72_play import BASE, PRE, STEPS, TEST
from v8_collect import digest

PLAN = BASE / "plan.json"
RECORD = Path("results/graph72-training.json")


def assemble(prior, histories):
    wanted = {(h, s): v for b in prior[PRE:] for h, s, k, v, _ in b if k == "second"}
    cuts = {}
    for row in histories:
        key = row["hero"], row["opening"]
        if key not in wanted or row.get("act", 0) < 2:
            continue
        path = row["actions"]
        n = len(wanted[key])
        if len(path) <= n or list(map(list, path[:n])) != wanted[key]:
            continue
        start = begin(row, 2)
        i = next(i for i in range(start, n + 1) if path[i][0] == 10 and path[i][2] > 1)
        if not 0 < i <= n or cuts.setdefault(key, i) != i:
            raise ValueError("ambiguous first draft")
    if set(cuts) != set(wanted):
        raise ValueError("missing earlier prefix")
    result = list(prior[:PRE])
    for rows in prior[PRE:]:
        result.append(
            [
                [h, s, k, p[: cuts[h, s]] if k == "second" else p, t]
                for h, s, k, p, t in rows
            ]
        )
    validate(result)
    return result


def validate(plan):
    if len(plan) != STEPS or any(len(b) != 16 for b in plan):
        raise ValueError("incorrect budget")
    if any(
        s in TEST or 184700000 <= s < 184700128 or 184900000 <= s < 184900006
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
    prior = previous()
    start, third, _ = data()
    plan = assemble(prior, original() + old()[0] + start + third)
    record = {
        "generator": digest(Path(__file__)),
        "schedule": stamp(plan),
        "parent": stamp(prior),
        "moved_earlier": {
            h: sum(
                len(v[3]) < len(u[3])
                for a, b in zip(prior[PRE:], plan[PRE:], strict=True)
                for u, v in zip(a, b, strict=True)
                if u[0] == h and u[2] == "second"
            )
            for h in HEROES
        },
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
    ref = json.loads(Path("runs/g66/full/step64/edges.json").read_text())
    (BASE / "boost.json").write_text(
        encode({"coefficients": [4 * x for x in ref["coefficients"]]})
    )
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
