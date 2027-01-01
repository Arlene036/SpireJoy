"""Selected late starts only. Can the policies win again with the pick left free?"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g126_collect as old
from g26_eval import encode
from g53_screen import execute
from g127_bank import MARK
from g127_play import settings, stamp
from g127_return import records
from joyrm.sequence125 import evaluate
from v8_collect import digest

STREAMS = range(127300001, 127300017)
KEYS = ("parent", "legacy", "survival", "joint")


def cases():
    hits = defaultdict(list)
    for key, q in records():
        if q.get("cap"):
            continue
        n = int(sum(t[6] for y in q["ys"] for t in y))
        if n:
            h, s, *_ = key.split("-")
            hits[h, int(s)].append((q["j"], key, n, q["act"], q["at"]))
    for (h, s), group in sorted(hits.items()):
        j, key, _, act, at = min(group)
        x = old.load(old.ROOT / (key + ".bin"))
        # Use only the decision prefix and results of finished fights as invariants.
        yield {
            "hero": h,
            "opening": s,
            "act": act,
            "menus": len(group),
            "wins": sum(t[2] for t in group),
            "cut": x["prefix"][:j],
            "decision": x["prefix"][j],
            "prior": [x["events"][str(i)] for i in range(at)],
        }


def repeat(job):
    t, k, u = job
    c, e = settings(k, t["hero"], t["opening"], False)
    c[0] = old.BIN
    n = len(t["cut"])
    e.update(
        SPIRE_STREAM=str(u),
        SPIRE_SAMPLE122=str(1000000007 * u + t["opening"]),
        SPIRE_PREFIX62=encode(t["cut"]),
        SPIRE_TRAIL54="1",
    )
    g = json.loads(execute(c, e).stdout)
    x = g["trace54"]
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != n
        or x[:n] != t["cut"]
        or x[n][::2] != t["decision"][::2]
        or any(g["bosses"][str(i)] != b for i, b in enumerate(t["prior"]))
    ):
        raise ValueError("different state")
    if "cap" in g:
        return Counter(censored=1)
    j = evaluate(g["bosses"], g["won"])["J"]
    return Counter(n=1, won=int(g["won"]), high=int(g["won"] and j >= 0.70), J=j)


def report(n):
    inputs = {
        str(p): digest(Path(p))
        for p in (MARK, old.MARK, old.BIN, "g127_recheck.py", "joyrm/sequence125.py")
    }
    out = {
        "source": inputs,
        "policies": {k: stamp(k) for k in KEYS},
        "streams": len(STREAMS),
        "cases": [],
    }
    with ProcessPoolExecutor(n) as pool:
        for t in cases():
            row = {key: t[key] for key in ("hero", "act", "menus", "wins")}
            for k in KEYS:
                row[k] = dict(
                    sum(pool.map(repeat, [(t, k, u) for u in STREAMS]), Counter())
                )
            print(row, flush=True)
            out["cases"].append(row)
    if out["policies"] != {k: stamp(k) for k in KEYS}:
        raise ValueError("changed policies")
    return out


if __name__ == "__main__":
    Path("results/graph127-recheck.json").write_text(
        encode(report(int(sys.argv[1]))) + "\n"
    )
