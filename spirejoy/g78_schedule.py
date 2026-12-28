"""Reverse curriculum. Replay only as far as the intervention point."""

import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g76_schedule import HOLD
from g76_schedule import PLAN as PARENT
from g78_front import BASE, FILE, history
from v8_collect import digest

PLAN = BASE / "plan.json"


def root(row, i, kind):
    actions = row["actions"]
    if kind == "finish":
        first = row["start"]
        choices = [
            j
            for j, (t, _, n) in enumerate(actions)
            if j >= first and t in (1, 2) and n > 1
        ]
        j = choices[(3 - i // 8) * len(choices) // 4]
        sweep = "1,2"
    elif kind == "late":
        j = [
            j
            for j, (t, _, n) in enumerate(actions)
            if j < row["start"] and t == 10 and n > 1
        ][-1 - i // 16]
        sweep = "10"
    else:
        raise ValueError(kind)
    return [row["hero"], row["opening"], kind, actions[:j], sweep]


def make():
    plan = json.loads(PARENT.read_text())
    exclude = {x[1] for b in plan for x in b} | {
        x[1] for x in json.loads(HOLD.read_text())
    }
    rows = history()
    counts = {}
    rng = Random(7801)
    for h in HEROES:
        bank = [r for r in rows if r["hero"] == h]
        winners = [r for r in bank if r["won"]]
        rng.shuffle(winners)
        if any(x["opening"] in exclude for x in bank):
            raise ValueError("bank overlap")
        counts[h] = {
            "starts": len(bank) // 8,
            "openings": len({r["opening"] for r in bank}),
            "won_openings": len({r["opening"] for r in winners}),
            "wins": len(winners),
            "trials": len(bank),
            "caps": sum(x["cap"] for x in bank),
            "wins_by_combat_T": {
                str(t): sum(x["stream"] % 2 == j for x in winners)
                for j, t in enumerate((1, 0.3))
            },
        }
        for i, b in enumerate(plan[64:]):
            for u, (slot, kind) in enumerate((("entry", "finish"), ("second", "late"))):
                j = next(j for j, x in enumerate(b) if x[0] == h and x[2] == slot)
                b[j] = root(winners[(i + u) % len(winners)], i, kind)
        for kind in ("finish", "late"):
            counts[h][kind + "_distinct"] = len(
                {encode(x) for b in plan[64:] for x in b if x[0] == h and x[2] == kind}
            )
    return plan, {"bank": digest(FILE), "groups": counts}


def curriculum(name):
    return json.loads(PLAN.read_text())


if __name__ == "__main__":
    plan, summary = make()
    if PLAN.exists() and encode(plan) != PLAN.read_text():
        raise ValueError("changed schedule")
    PLAN.write_text(encode(plan))
    Path("results/graph78-front.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
