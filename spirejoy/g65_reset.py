"""Validate reset integrity and count self-play search separately from PPO."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g62_bank import settings
from g62_expand import begin, bosses
from g62_reset import describe
from g62_schedule import stamp
from g63_front import data
from g64_mix import BIN
from g64_schedule import get
from g65_schedule import schedule
from v8_collect import digest


def consistent(row):
    h, s = row["hero"], row["opening"]
    c, e = settings("strict", h, s)
    c[5] = "eval"
    e["SPIRE_TRAIL54"] = "1"
    ref = json.loads(execute(c, e).stdout)
    if ref["trace54"] != row["actions"] or ref["gates54"] != row["gates"]:
        raise ValueError("wrong root")
    c[0] = BIN
    checks = Counter()
    offered = [j for j, (t, _, n) in enumerate(row["actions"]) if t == 10 and n > 1]
    for j in [begin(row, 3), *bosses(row), *offered[-1:]]:
        e["SPIRE_PREFIX62"] = encode(row["actions"][:j])
        r = json.loads(execute(c, e).stdout)
        if (
            r["restart62"] != j
            or any(
                r[k] != ref[k]
                for k in ("won", "floor", "deck", "end", "bosses", "trace54", "gates54")
            )
            or any(r[k] != [t for t in ref[k] if t[0] >= j] for k in ("kg", "probes51"))
        ):
            raise ValueError("restart drift")
        checks.update(
            resets=1,
            forced=j,
            subsequent=r["end"] - j,
            menus=len(r["kg"]),
            probes=len(r["probes51"]),
        )
    return checks


def main(n):
    stages = data()
    with ThreadPoolExecutor(n) as pool:
        checks = sum(
            pool.map(consistent, [r for r in stages[0] if r["act"] == 3]), Counter()
        )
    pools = get()
    plan = schedule(pools)
    summary = {}
    for (h, k), paths in pools.items():
        roots = [
            (s, encode(seq))
            for batch in plan
            for hero, s, kind, seq, _ in batch
            if (hero, kind) == (h, k)
        ]
        summary[h + "/" + k] = {
            "starts": len(paths),
            "available": sum(map(len, paths.values())),
            "draws": len(roots),
            "used": len(set(roots)),
            "openings": len({s for s, _ in roots}),
        }
    result = {
        "schedule": stamp(plan),
        "checks": checks,
        "roots": summary,
        "search": {
            k: describe(a)
            for k, a in zip(("bank", "third", "final"), stages, strict=True)
        },
        "code": digest(Path(__file__)),
    }
    print(checks, summary)
    Path("results/graph65-reset.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
