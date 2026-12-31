"""Audit every observed paid redraw after active compression to eight live cards."""

import json
from collections import Counter
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g91_receipts import loops
from g103_play import BASE, NEW, settings
from joyrm.realized import timeline
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw


def follow(seq, plays, hit, ids, start):
    last, drawn, paid = {}, {}, {}
    for j, (turn, _, _, e) in seq:
        if j < start:
            continue
        if e[0] == "draw":
            drawn[e[1]] = j
        p = plays.get(j)
        if j not in hit or not p or p.auto or p.uid not in ids:
            continue
        item = [p.key, turn, hit[j]]
        if p.uid in last:
            end, prev = last[p.uid]
            if 0 <= end < drawn.get(p.uid, -1) < j:
                paid.setdefault(p.uid, []).append([prev, item])
        last[p.uid] = (p.end, item)
    return list(paid.values())


def profile(b):
    seq, plays = timeline(b)
    a, n = b["original"]
    ids = range(a, a + n)
    burn = [
        (j, e[1])
        for p in plays.values()
        for j, e in p.events["burn"]
        if e[1] != p.uid and e[1] in ids
    ]
    i, t, z = next(
        (i, t, z)
        for i, t, z in b["zones"]
        if not z[3]
        and sum(map(len, z[:3])) <= 8
        and any(j < i and u in z[4] for j, u in burn)
    )
    limit = window(b, True)
    hit = Counter()
    for j, node, value in raw(b, limit, True)["ledger"]:
        if value > 0 and seq[j][1][3][0] == "hit":
            hit[node] += value
    pairs = follow(seq, plays, hit, ids, i)
    if not pairs:
        raise ValueError("no linked redraw")
    return {
        "act": b["act"],
        "cleared": b["cleared"],
        "turn": t,
        "J": scalar(credit(b, limit=limit)[0]),
        "initial": n,
        "live": sum(map(len, z[:3])),
        "active": len({u for j, u in burn if j < i and u in z[4]}),
        "pairs": pairs,
    }


def check(k):
    receipt = Path(f"results/graph103-{k}-receipts.json")
    jobs = json.loads((BASE / (k + "-examples.json")).read_text())
    rows = []
    for case in jobs:
        if not case["paid_8_redrawn"]:
            continue
        if case["hero"] != "Ironclad":
            raise ValueError("unexpected character")
        cmd, e = settings(k, "Ironclad", case["seed"], False)
        g = json.loads(execute(cmd, e).stdout)
        fights = [
            b
            for b in g["bosses"].values()
            if b["room"] == "boss" and loops(b)["paid_8_redrawn"]
        ]
        if (
            g["restart62"]
            or g["won"] != case["won"]
            or g["floor"] != case["floor"]
            or len(fights) != case["paid_8_redrawn"]
        ):
            raise ValueError("different replay")
        rows.extend(profile(b) for b in fights)
    if len(rows) != json.loads(receipt.read_text())["bosses"].get("paid_8_redrawn", 0):
        raise ValueError("incomplete sample")
    return {"input": digest(receipt), "battles": rows}


if __name__ == "__main__":
    data = {
        "source": digest(Path(__file__)),
        "actors": {k: check(k) for k in ("control", *NEW)},
    }
    Path("results/graph103-instances.json").write_text(encode(data) + "\n")
