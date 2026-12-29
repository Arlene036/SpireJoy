"""Matched self-play curriculum. Never label the action taken by the search policy."""

import json
from collections import Counter
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g76_schedule import HOLD
from g80_fresh import schedule
from g81_bank import BANK, BASE
from g81_play import KEYS, PRE, STEPS, TEST
from g81_reach import OUT, read
from v8_collect import digest

PLAN = BASE / "plan.json"


def windows(path):
    row = path["best"]
    actions = row["actions"]
    j = 0
    out = []
    for i, (kind, _, n) in enumerate(actions):
        while j + 1 < len(row["gates"]) and row["gates"][j + 1][0] <= i:
            j += 1
        _, act, floor, _, room = row["gates"][j]
        if n > 1 and i and (kind == 10 or (kind in (1, 2) and room == "boss")):
            out.append((act, floor, i, kind, path["opening"], row["won"]))
    return out


def targets(bank, h):
    rng = Random(8184)
    rows = [v for v in bank if v["hero"] == h]
    groups = {"early": [], "middle": [], "late": [], "boss": []}
    for path in rows:
        w = windows(path)
        for item in w:
            a, f, _, k, _, _ = item
            if k == 10:
                groups[("early", "middle", "late")[a - 1]].append(item)
            elif f == max(x[1] for x in w if x[3] != 10):
                groups["boss"].append(item)
    for key in ("late", "boss"):
        pool = groups[key]
        if not pool:
            raise ValueError(("no advanced states", h, key))
        advanced = [x for x in pool if x[5]] or [
            x for x in pool if x[1] >= max(v[1] for v in pool) - 1
        ]
        if key == "boss":
            pool = [v for v in pool if v[0] >= 2]

        def cycle(items, n):
            order = list(items)
            if not order:
                raise ValueError("empty pool")
            while n:
                rng.shuffle(order)
                take = min(n, len(order))
                yield from order[:take]
                n -= take

        # Reserve half of each advanced stratum for the deepest frontiers.
        groups[key] = [
            x for p in zip(cycle(advanced, 32), cycle(pool, 32), strict=True) for x in p
        ]
    for k in ("early", "middle"):
        rng.shuffle(groups[k])
        if not groups[k]:
            raise ValueError(("empty stratum", h, k))
    return groups


def build():
    bank = read()
    plan = schedule()[:PRE]
    seeds = {p["opening"] for p in bank}
    deny = (
        {r[1] for b in plan for r in b}
        | set(TEST)
        | {r[1] for r in json.loads(HOLD.read_text())}
    )
    if seeds & deny:
        raise ValueError("overlap")
    pools = {h: targets(bank, h) for h in HEROES}
    lookup = {v["opening"]: v["best"] for v in bank}
    for i in range(STEPS - PRE):
        batch = []
        for j, h in enumerate(HEROES):
            for u, (kind, sw) in enumerate(
                (("draft", "10"), ("draft", "10"), ("combat", "1,2"), ("map", "9"))
            ):
                s = 202500000 + 8 * i + 4 * j + u
                if s in deny | seeds:
                    raise ValueError("fresh overlap")
                deny.add(s)
                batch.append([h, s, kind, [], sw])
            for key, items in pools[h].items():
                a, _, ix, k, s, _ = items[i % len(items)]
                cut = lookup[s]["actions"][:ix]
                if not cut or (
                    k == 10 and a != {"early": 1, "middle": 2, "late": 3}[key]
                ):
                    raise ValueError("wrong cut")
                batch.append([h, s, key, cut, "10" if k == 10 else "1,2"])
        plan.append(batch)
    PLAN.write_text(encode(plan))
    summary = {}
    for h in HEROES:
        rs = [v for v in bank if v["hero"] == h]
        sub = [x for b in plan[PRE:] for x in b if x[0] == h and x[3]]
        summary[h] = {
            "starts": len(rs),
            "searches": sum(len(z["history"]) + len(z["extra"]) for z in rs),
            "reached": {
                str(i): sum(v["best"]["acts"] >= i for v in rs) for i in range(1, 5)
            },
            "wins": sum(v["best"]["won"] for v in rs),
            "unique": {
                k: len({(x[1], len(x[3])) for x in sub if x[2] == k}) for k in pools[h]
            },
            "uses": Counter(x[2] for x in sub),
        }
    Path("results/graph81-bank.json").write_text(
        encode(
            {
                "heroes": summary,
                "files": {str(p): digest(p) for p in (PLAN, OUT, BANK, Path(__file__))},
            }
        )
        + "\n"
    )
    print(summary)


def curriculum(name):
    if name not in KEYS:
        raise ValueError(name)
    return json.loads(PLAN.read_text())


def tasks(arm, folder, plan, i):
    if not PRE <= i < STEPS:
        raise ValueError(i)
    return [
        (
            folder,
            h,
            s,
            83000000 + 32 * i + 2 * j + u,
            cut,
            sw if not u else None,
            key,
            "block",
            "unit",
        )
        for j, (h, s, key, cut, sw) in enumerate(plan[i])
        for u in (0, 1)
    ]


if __name__ == "__main__":
    build()
