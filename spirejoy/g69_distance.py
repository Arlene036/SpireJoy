"""Diagnostic on known training starts only. Never count these as fresh wins."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g62_schedule import stamp as fingerprint
from g69_play import ARMS, PRE, configured, folder, stamp
from g69_schedule import PLAN, schedule
from v8_collect import digest

STREAMS = range(6907000, 6907032)
KEYS = ("full", "base", "win")


def prefixes(plan):
    # One curriculum trajectory per training opening, chosen without a suffix replay.
    entries = {}
    inside = []
    for batch in plan[PRE:]:
        for h, s, k, prefix, _ in batch:
            if k == "entry":
                entries.setdefault((h, s), prefix)
            if k == "inside":
                inside.append((h, s, prefix))
    for (h, s), p in entries.items():
        a = next(t for hh, ss, t in inside if (h, s) == (hh, ss) and t[: len(p)] == p)
        j = max(i for i, (d, _, n) in enumerate(p) if d == 10 and n > 1)
        if not 0 < j < len(p) < len(a):
            raise ValueError("unmatched cuts")
        yield h, s, {"draft": p[:j], "entrance": p, "inside": a}


def trial(task):
    k, h, s, p, t = task
    cfg = ARMS[k]
    cmd, env = configured(folder(cfg), h, s, t, cfg.horizon, cfg.mode, cfg.graph)
    env.update(SPIRE_PREFIX62=encode(p), SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["retry"]
        or g["practice"]
        or "cap" in g
        or g["trace54"][: len(p)] != p
        or g["restart62"] != len(p)
        or g["end"] != len(g["trace54"])
    ):
        raise ValueError("bad replay")
    boss = [x for x in g["bosses"].values() if x["act"] == 3 and x["room"] == "boss"]
    if bool(g["won"]) != (len(boss) == 2 and all(b["cleared"] for b in boss)):
        raise ValueError("unverified win")
    return int(g["won"])


def main(n):
    out = {
        "plan": digest(PLAN),
        "actors": {k: stamp(k) for k in KEYS},
        "source": digest(Path(__file__)),
        "streams": list(STREAMS),
        "rows": [],
    }
    with ThreadPoolExecutor(n) as pool:
        for h, s, variants in prefixes(schedule()):
            for point, p in variants.items():
                row = {
                    "hero": h,
                    "opening": s,
                    "cut": point,
                    "prefix": fingerprint(p),
                    "index": len(p),
                }
                for k in KEYS:
                    row[k] = list(pool.map(trial, [(k, h, s, p, t) for t in STREAMS]))
                print(h, s, point, [sum(row[k]) for k in KEYS], flush=True)
                out["rows"].append(row)
    Path("results/graph69-distance.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
