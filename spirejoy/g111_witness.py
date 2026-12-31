"""Verify search successes. These games never enter the natural-play leaderboard."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from g26_eval import encode
from g53_screen import execute
from g109_play import settings
from g111_bank import DIR, load
from joyrm.earned111 import evaluate
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

OUT = Path("results/graph111-witness.json")


def summarize(entries):
    if not entries:
        raise ValueError("missing stage")
    axes = {k: mean(a[k] for a in entries) for k in entries[0]}
    return {
        "battles": len(entries),
        "axes": axes,
        "mean": scalar(axes),
        "high": sum(scalar(r) >= 0.70 for r in entries),
    }


def witness(r):
    b = r["best"]
    c, e = settings("stock", r["hero"], r["opening"], False)
    t = (0.25, 0.45, 0.65, 0.30, 0.85)[len(r["log"]) % 5] if r["log"] else 0.3
    e.update(
        SPIRE_FAMILIES60=f"{t},1,1",
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(b["stream"]),
        SPIRE_PREFIX62=encode(b["actions"][: b["cut"]]),
    )
    g = json.loads(execute(c, e).stdout)
    if (
        not g["won"]
        or g["trace54"] != b["actions"]
        or g["gates54"] != b["gates"]
        or g["restart62"] != b["cut"]
        or g["retry"]
        or g["practice"]
        or "cap" in g
    ):
        raise ValueError("failed to replay witness")
    fights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    scores = [credit(f, limit=window(f, True))[0] for f in fights]
    result = evaluate(g, full=True)
    by = {
        str(act): summarize(
            [a for a, f in zip(scores, fights, strict=True) if f["act"] == act]
        )
        for act in (1, 2, 3)
    }
    last = fights[-1]
    uses = Counter(a[2] for _, (*_, a) in last["events"] if a[0] == "play")
    if abs(summarize(scores)["mean"] - result["average"]) > 1e-8:
        raise ValueError("mismatched rule")
    return {
        "hero": r["hero"],
        "previous": bool(r["prior"]),
        "attempts": len(r["log"]),
        "total_actions": len(b["actions"]),
        "restored": b["cut"],
        "size": len(g["deck"]),
        "overall": result["average"],
        "earned": result["joy"],
        "by_act": by,
        "end_boss": last["boss"],
        "end_turns": last["turns"],
        "end_plays": uses,
        "end_value": scalar(scores[-1]),
        "end_axes": scores[-1],
    }


def report():
    return {
        "code": digest(Path(__file__)),
        "bank": digest(DIR / "index.json"),
        "observations": [witness(r) for r in load() if r["best"]["won"]],
    }


if __name__ == "__main__":
    data = report()
    OUT.write_text(encode(data) + "\n")
    for a in data["observations"]:
        print(
            a["hero"],
            a["overall"],
            [round(t["mean"], 3) for t in a["by_act"].values()],
            round(a["end_value"], 3),
            Counter(a["end_plays"]).most_common(6),
        )
