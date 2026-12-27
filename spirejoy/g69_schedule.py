"""Freeze the curriculum before any training arm can consume it."""

import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g62_expand import bosses
from g62_schedule import stamp
from g64_schedule import buckets, get
from g65_schedule import schedule as previous
from g69_bank import BANK, run
from g69_play import BASE, PRE, STEPS, TEST
from g69_repair import DEST, repair
from v8_collect import digest

PLAN = BASE / "plan.json"
FRESH = 178100000


def assemble(pools, old):
    # Reuse the first-stage training ledger unchanged.
    plan = previous(old)[:PRE]
    rng = Random(69009)
    sources = {}
    fallback = []
    for h in HEROES:
        for kind in ("inside", "entry", "late", "fight"):
            cell = pools[h, kind]
            if not cell:
                cell = old[h, kind]
                fallback.append([h, kind])
            keys = sorted(cell)
            rng.shuffle(keys)
            if not keys:
                raise ValueError("missing training stratum")
            sources[h, kind] = (keys, cell)
    for i in range(STEPS - PRE):
        batch = []
        for h in HEROES:
            for j in range(8):
                kind = ("inside", "entry", "late", "fight")[j] if j < 4 else "new"
                if j < 4:
                    keys, cell = sources[h, kind]
                    seed = keys[i % len(keys)]
                    prefix = cell[seed][i // len(keys) % len(cell[seed])]
                else:
                    seed = FRESH + 4 * i + j - 4
                    prefix = []
                if seed in TEST:
                    raise ValueError("test leakage")
                fork = "1,2" if j in (0, 1, 3, 5) else "10"
                batch.append((h, seed, kind, prefix, fork))
        plan.append(batch)
    return plan, fallback


def prepare():
    old = get()
    rows = run()
    repairs = []
    # Active exploration is a separate command. This reader never fabricates a missing row.
    for r in rows:
        if bosses(r) and not r["won"]:
            path = DEST / f"{r['hero']}-{r['opening']}.json"
            if not path.exists():
                raise ValueError("missing search result")
            repairs.append(repair(r))
    by = {(r["hero"], r["opening"]): r for r in repairs}
    combined = [by.get((r["hero"], r["opening"]), r) for r in rows]
    pools = buckets(combined, [])
    for row in combined:
        if not row["won"]:
            continue
        # Vary the decision depth in the final battle. Stop BEFORE each chosen decision.
        h, s = row["hero"], row["opening"]
        a = row["actions"]
        j = bosses(row)[1]
        indices = [i for i in range(j, len(a)) if a[i][0] in (1, 2) and a[i][2] > 1]
        if indices:
            pivots = sorted(
                {
                    indices[min(len(indices) - 1, len(indices) * l // 8)]
                    for l in range(2, 8)
                }
            )
            pools[h, "inside"][s] = [a[:i] for i in pivots]
    plan, fallback = assemble(pools, old)
    summary = {}
    for h in HEROES:
        selected = [x for x in rows if x["hero"] == h]
        fixed = [x for x in repairs if x["hero"] == h]
        summary[h] = {
            "initial": len(selected),
            "attempts": sum(len(r["attempts"]) for r in selected),
            "repairs": sum(len(r["repairs"]) for r in fixed),
            "repaired_openings": len(fixed),
            "won_before": sum(r["won"] for r in selected),
            "final_before": sum(len(bosses(r)) == 2 for r in selected),
            "final_after": sum(len(bosses(r)) == 2 for r in combined if r["hero"] == h),
            "solved": [r["opening"] for r in combined if r["hero"] == h and r["won"]],
            "used": {
                k: len(
                    {
                        s
                        for batch in plan[PRE:]
                        for hh, s, t, _, _ in batch
                        if hh == h and t == k
                    }
                )
                for k in ("inside", "entry", "late", "fight", "new")
            },
            "caps": sum(q[4] for r in selected for q in r["attempts"])
            + sum(q[4] for r in fixed for q in r["repairs"]),
        }
    report = {
        "generators": {f: digest(Path(f)) for f in ("g69_bank.py", "g69_repair.py")},
        "bank": digest(BANK),
        "repair": stamp(repairs),
        "fallback": fallback,
        "heroes": summary,
        "schedule": stamp(plan),
    }
    path = Path("results/graph69-training.json")
    for p, r in ((PLAN, plan), (path, report)):
        if p.exists() and json.loads(p.read_text()) != json.loads(encode(r)):
            raise ValueError("changed training schedule")
        p.write_text(encode(r) + "\n")
    print(report, flush=True)


def schedule():
    plan = json.loads(PLAN.read_text())
    if (
        len(plan) != STEPS
        or stamp(plan)
        != json.loads(Path("results/graph69-training.json").read_text())["schedule"]
    ):
        raise ValueError("inconsistent training schedule")
    return plan


if __name__ == "__main__":
    record = Path("results/graph69-training.json")
    if PLAN.exists() and record.exists():
        schedule()
        summary = json.loads(record.read_text())
        if summary["bank"] != digest(BANK):
            raise ValueError("changed bank")
        print(summary)
    else:
        prepare()
