"""Select self-generated prefixes. The optimizer never sees the prefix as action labels."""

import gzip
import json
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g76_schedule import HOLD
from g81_reach import read
from g82_play import BASE, KEYS, PRE, STEPS, TEST
from v8_collect import digest

PLAN = BASE / "plan.json"
PARENT = Path("results/graph81-plan.json.gz")


def leads(r):
    """Locate legal combat choices in the fight immediately preceding each boss."""
    gates = r["gates"]
    actions = r["actions"]
    prev = None
    out = []
    for i, (start, a, _, battle, room) in enumerate(gates):
        if battle is None:
            continue
        if room == "boss" and prev is not None:
            j, pa, _ = prev
            if pa == a:
                menu = [
                    x
                    for x in range(gates[j][0], gates[j + 1][0])
                    if x and actions[x][0] in (1, 2) and actions[x][2] > 1
                ]
                if menu:
                    out.append((a, menu))
        prev = (i, a, start)
    return out


def choose(rows, h, rng):
    pools = {1: [], 2: [], 3: []}
    for r in rows:
        if r["hero"] == h:
            for a, windows in leads(r["best"]):
                pools[a].append((r["opening"], windows))
    out = {}
    for i, n in ((1, 64), (2, 32), (3, 32)):
        items = pools[i]
        if not items:
            raise ValueError("no consecutive fights")
        events = []
        while len(events) < n:
            rng.shuffle(items)
            for s, windows in items:
                if len(events) == n:
                    break
                k = rng.choice(windows)
                events.append((s, k))
        out[i] = events
    return out


def build():
    BASE.mkdir(parents=True, exist_ok=True)
    rows = read()
    paths = {r["opening"]: r["best"]["actions"] for r in rows}
    plan = json.loads(gzip.decompress(PARENT.read_bytes()))
    held = set(TEST) | {r[1] for r in json.loads(HOLD.read_text())}
    if held.intersection(paths) or any(x[1] in held for b in plan for x in b):
        raise ValueError("held start")
    by = {}
    for h in HEROES:
        groups = choose(rows, h, Random(8299))
        by[h] = {
            str(a): {
                "count": len(q),
                "starts": len({s for s, _ in q}),
                "positions": len(set(q)),
            }
            for a, q in groups.items()
        }
        for j, batch in enumerate(plan[PRE:]):
            for x in batch:
                if x[0] != h or x[2] not in ("combat", "boss"):
                    continue
                first = x[2] == "combat"
                a = 1 if first else 2 + j % 2
                s, at = groups[a][j if first else j // 2]
                x[:] = [h, s, "lead1" if first else "lead2", paths[s][:at], "1,2"]
    if len(plan) != STEPS or any(sum(bool(q[3]) for q in b) != 10 for b in plan[PRE:]):
        raise ValueError("wrong reset count")
    PLAN.write_text(encode(plan))
    Path("results/graph82-plan.json.gz").write_bytes(
        gzip.compress(PLAN.read_bytes(), mtime=0)
    )
    src = Path(__file__).name
    doc = {
        "heroes": by,
        "files": {str(f): digest(Path(f)) for f in (src, PLAN, PARENT)},
    }
    Path("results/graph82-pool.json").write_text(encode(doc) + "\n")
    print(by)


def curriculum(k):
    if k not in KEYS:
        raise ValueError(k)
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
            sw if u == 0 else None,
            key,
            "block",
            "unit",
        )
        for j, (h, s, key, cut, sw) in enumerate(plan[i])
        for u in (0, 1)
    ]


if __name__ == "__main__":
    build()
