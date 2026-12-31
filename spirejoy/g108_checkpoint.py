"""Post hoc. Fix a winning history and resample only its suffix. Never feed these states to training."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g106_rooms import marker
from g108_eval import file
from g108_play import settings, stamp
from v8_collect import digest

MODELS = ("full", "full_net")
REPS = 32


def trial(q):
    k, h, s, ref, i = q
    prefix, idx, snap = ref
    c, e = settings(k, h, s, False)
    e.update(
        SPIRE_PREFIX62=encode(prefix), SPIRE_STREAM=str(108201 + i), SPIRE_TRAIL54="1"
    )
    g = json.loads(execute(c, e).stdout)
    b = g["bosses"][str(idx)]
    if (
        g["restart62"] != len(prefix)
        or g["trace54"][: len(prefix)] != prefix
        or g["practice"]
        or g["retry"]
        or marker(b) != snap
    ):
        raise ValueError("changed entry")
    return {
        "n": 1,
        "won": int(g["won"]),
        "cleared": int(b["cleared"]),
        "cap": int("cap" in g),
    }


def analyze(row, pool):
    h, s = row["hero"], row["opening"]
    c, e = settings("full", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    seq = g["trace54"]
    if (
        not g["won"]
        or len(seq) != row["steps"]
        or g["restart62"]
        or g["retry"]
        or g["practice"]
    ):
        raise ValueError("invalid winner")
    rows = []
    prior = 0
    for t, a, f, idx, room in g["gates54"]:
        if idx is None or not room:
            continue
        b = g["bosses"][str(idx)]
        n = b["original"][1]
        choose = room == "boss" or (prior and n >= 2 * prior)
        prior = n
        if not choose or not b["zones"]:
            continue
        snap = marker(b)
        rec = {
            "floor": f,
            "fight": idx,
            "room": room,
            "act": a,
            "size": n,
            "snapshot": snap,
        }
        for k in MODELS:
            tally = Counter()
            for x in pool.map(
                trial, [(k, h, s, (seq[:t], idx, snap), i) for i in range(REPS)]
            ):
                tally.update(x)
            rec[k] = tally
        rows.append(rec)
        print(f, n, rec["full"], rec["full_net"], flush=True)
    return {"hero": h, "opening": s, "points": rows}


def main(n):
    data = {
        "actors": {k: stamp(k) for k in MODELS},
        "source": digest(Path(__file__)),
        "data": digest(file("full")),
        "runs": [],
    }
    with ThreadPoolExecutor(n) as pool:
        for row in map(json.loads, file("full").read_text().splitlines()[1:]):
            if row["won"]:
                data["runs"].append(analyze(row, pool))
    Path("results/graph108-checkpoints.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
