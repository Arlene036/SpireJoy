"""Reproduce wins and decompose terminal scores. The score definition stays locked."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    from g57_uid import install

    install()

from g26_eval import encode
from g53_screen import execute
from g91_receipts import loops
from g100_eval import read
from g100_play import ARMS, settings
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def battle(b):
    axes = credit(b, limit=window(b, True))[0]
    ids = range(b["original"][0], sum(b["original"]))
    logged = [e for _, (_, _, _, e) in b["events"]]
    draws = Counter(e[1] for e in logged if e[0] == "draw")
    plays = Counter(e[1] for e in logged if e[0] == "play")
    burn = [e[1] for e in logged if e[0] == "burn"]
    stable = [sum(map(len, z[:3])) for _, _, z in b["zones"] if not z[3] and z[4]]
    return {
        "act": b["act"],
        "room": b["room"],
        "boss": b["boss"],
        "axes": axes,
        "j": scalar(axes),
        "original": len(ids),
        "played": sum(plays.values()),
        "redrawn_originals": sum(draws[i] > 1 for i in ids),
        "played_twice": sum(plays[i] > 1 for i in ids),
        "burn_events": len(burn),
        "burnt_originals": len(set(burn).intersection(ids)),
        "min_pool_after_exhaust": min(stable, default=None),
        "last_strength_sample": b["strength"][-1] if b["strength"] else None,
        "loop": loops(b),
    }


def review(k, r, configure=settings):
    a = execute(*configure(k, r["hero"], r["opening"]))
    g = json.loads(a.stdout)
    rows = [
        v
        for v in map(json.loads, a.stderr.splitlines())
        if isinstance(v, list) and len(v) == 4
    ]
    if (
        not g["won"]
        or g["practice"]
        or g["retry"]
        or g["restart62"]
        or sha256(encode(rows).encode()).hexdigest() != r["trace54"]
    ):
        raise ValueError("different run")
    bs = [battle(g["bosses"][str(i)]) for i in range(len(g["bosses"]))]
    value = mean(b["j"] for b in bs)
    if abs(value - r["complete_j"]) > 1e-6:
        raise ValueError("terminal score mismatch")
    bosses = [b for b in bs if b["act"] == 3 and b["room"] == "boss"]
    return {
        "key": k,
        "hero": r["hero"],
        "opening": r["opening"],
        "actions": len(rows),
        "j": value,
        "proxy": int(r["complete_j"] >= 0.7),
        "size": len(g["deck"]),
        "removals": r["removals"]
        if isinstance(r["removals"], int)
        else len(r["removals"]),
        "encounters": len(bs),
        "mean_by_act": [mean(b["j"] for b in bs if b["act"] == i) for i in (1, 2, 3)],
        "final_bosses": bosses,
        "late_mean": mean(b["j"] for b in bosses) if bosses else None,
    }


if __name__ == "__main__":
    games = [
        review(k, r)
        for k in ARMS
        for rows in read(k).values()
        for r in rows
        if r["won"]
    ]
    Path("results/graph100-wins.json").write_text(
        encode({"source": digest(Path(__file__)), "verified": games}) + "\n"
    )
