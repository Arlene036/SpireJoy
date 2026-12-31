"""How late can a run still qualify, at its observed number of battles? Training paths only."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g81_bank import BANK
from g81_reach import OUT, read
from g102_play import TEST, settings, stamp
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest


def bounds(acts, scores):
    if not scores or len(acts) != len(scores) or any(not 0 <= s <= 1 for s in scores):
        raise ValueError("invalid score history")
    result = {}
    for a in (1, 2):
        before = [s for x, s in zip(acts, scores, strict=True) if x <= a]
        left = len(scores) - len(before)
        if left:
            result[str(a)] = {
                "before": len(before),
                "left": left,
                "ceiling": (sum(before) + left) / len(scores),
                "required": (0.7 * len(scores) - sum(before)) / left,
            }
    return result


def one(r):
    p = r["best"]
    c, e = settings("cold", r["hero"], r["opening"], False)
    e.update(SPIRE_PREFIX62=encode(p["actions"]), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if (
        r["opening"] in TEST
        or g["practice"]
        or g["retry"]
        or "cap" in g
        or not (len(p["actions"]) == g["restart62"] == g["end"])
        or p["actions"] != g["trace54"]
        or p["gates"] != g["gates54"]
        or g["won"] != p["won"]
        or g["floor"] != p["floor"]
    ):
        raise ValueError("history not reproduced")
    fights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    axes = [credit(b, limit=window(b, True))[0] for b in fights]
    j = [scalar(x) for x in axes]
    value = evaluate(g, full=True)["joy"]
    if abs(value - sum(j) / len(j)) > 1e-7:
        raise ValueError("different terminal score")
    return {
        "hero": r["hero"],
        "won": p["won"],
        "J": value,
        "peak": max(j),
        "boss_scores": [
            s for s, b in zip(j, fights, strict=True) if b["room"] == "boss"
        ],
        "battles": len(j),
        "bounds": bounds([b["act"] for b in fights], j),
        "per_act": {
            str(a): [s for b, s in zip(fights, j, strict=True) if b["act"] == a]
            for a in (1, 2, 3)
        },
    }


if __name__ == "__main__":
    paths = [
        r
        for r in read()
        if any(
            t[1] == 3 and t[3] is not None and t[4] == "boss"
            for t in r["best"]["gates"]
        )
    ]
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        data = [dict(r, history=i) for i, r in enumerate(pool.map(one, paths), 1)]
    source = {
        "source": digest(Path(__file__)),
        "actor": stamp("cold"),
        "archives": [digest(BANK), digest(OUT)],
        "training_paths": data,
    }
    Path("results/graph102-ceiling.json").write_text(encode(source) + "\n")
