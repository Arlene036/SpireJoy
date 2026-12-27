"""Validate reset integrity and count self-play search separately from PPO."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g62_bank import read, settings
from g62_expand import begin, bosses, load
from g62_front import roots, verify
from g62_mix import BIN
from g62_schedule import buckets, schedule, stamp
from g62_widen import data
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
    for j in [begin(row, 3), *bosses(row)]:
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


def describe(rows):
    return {
        h: {
            "trials": len(a),
            "different_starts": len({r["opening"] for r in a}),
            "won": sum(r["won"] for r in a),
            "winning_starts": len({r["opening"] for r in a if r["won"]}),
            "caps": sum(r["cap"] for r in a),
            "stage3": sum(r.get("act") == 3 for r in a)
            if a and "act" in a[0]
            else None,
            "final": sum(len(bosses(r)) == 2 for r in a)
            if a and "gates" in a[0]
            else len(a),
        }
        for h in HEROES
        for a in [[r for r in rows if r["hero"] == h]]
    }


def main(n):
    base = read()
    extra = load(base)
    more, last = data()
    front = verify(base + extra)
    pools = buckets(base + extra, more, front + last)
    plan = schedule(pools)
    with ThreadPoolExecutor(n) as pool:
        checks = sum(
            pool.map(consistent, [r for r in base if r["act"] == 3]), Counter()
        )
    table = {
        k: describe(rows)
        for k, rows in zip(
            ("screen", "expand", "front", "widen", "late"),
            (base, extra, front, more, last),
            strict=True,
        )
    }
    out = {
        "source": digest(Path(__file__)),
        "checks": checks,
        "schedule": stamp(plan),
        "search": table,
        "unique_final": Counter(h for h, _, _ in roots(base + extra + more)),
        "pools": {
            h + "/" + k: {"openings": len(v), "prefixes": sum(map(len, v.values()))}
            for (h, k), v in pools.items()
        },
        "active": {
            h: {
                k: len({s for u, s, t, _, _ in a if h == u and k == t})
                for k in sorted({t for _, _, t, _, _ in a})
            }
            for a in [[job for batch in plan for job in batch]]
            for h in HEROES
        },
    }
    Path("results/graph62-reset.json").write_text(encode(out) + "\n")
    print(checks, out["active"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
