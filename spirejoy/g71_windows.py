"""Summaries of post-action window coverage. Player behavior never enters this study."""

import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g71_credit import value
from g71_play import BASE, KEYS, PRE, STEPS
from g71_schedule import schedule
from v8_collect import digest


def signature(values):
    return {
        i
        for i, v in enumerate(values)
        if isclose(v, max(values), abs_tol=1e-10, rel_tol=0)
    }


def measure(r, name):
    rows = [
        dict(zip(("won", "joy", "acts", "engine", "observed"), v, strict=True))
        for v in r["values"]
    ]
    if len(rows) < 2 or not 0 <= r["chosen"] < len(rows):
        raise ValueError("incomplete menu")
    for v in rows:
        if (
            v["won"] not in (0, 1)
            or v["acts"] not in (0, 1, 2)
            or not 0 <= v["joy"] <= 1
            or v["observed"] not in (0, 1, 2, 3)
            or not 0 <= v["engine"] <= v["observed"] / 3 + 1e-9
        ):
            raise ValueError("bad terminal target")
    y = [value(x, name, True) for x in rows]
    w = [value(x, "terminal", True) for x in rows]
    q = [value(x, "full", True) for x in rows]
    return {
        "options": len(rows),
        "won": sum(x["won"] for x in rows),
        "different_w": int(len({x["won"] for x in rows}) > 1),
        "different_acts": int(len({x["acts"] for x in rows}) > 1),
        "different_e3": int(len({x["engine"] for x in rows}) > 1),
        "different_return": int(max(y) - min(y) > 1e-8),
        "changed_winner": int(signature(w).isdisjoint(signature(q))),
        "same_exposure": int(len({x["observed"] for x in rows}) == 1),
        "complete": int(all(x["observed"] == 3 for x in rows)),
        **{f"seen{i}": sum(x["observed"] == i for x in rows) for i in range(4)},
        "mean_e3": fmean(x["engine"] for x in rows),
        "mean_return_spread": max(y) - min(y),
        "mean_terminal_spread": max(w) - min(w),
    }


def aggregate(data):
    total = Counter()
    for row in data:
        total.update(row)
    for k in list(total):
        if k.startswith("mean_"):
            total[k] /= len(data)
    return {
        **total,
        "menus": len(data),
        "complete_differences": sum(r["complete"] * r["different_e3"] for r in data),
        "same_exposure_differences": sum(
            r["same_exposure"] * r["different_e3"] for r in data
        ),
    }


def extract(name, plan):
    path = BASE / name / "train.jsonl"
    batches = list(map(json.loads, path.read_text().splitlines()))
    results = []
    for i, b in zip(range(PRE, STEPS), batches, strict=True):
        expected = {(h, s): (k, p) for h, s, k, p, t in plan[i] if t == "10"}
        stats = Counter()
        for r in b["outcomes"]:
            h, s = r["hero"], r["opening"]
            k, p = expected.pop((h, s))
            if k != r["phase"] or (p and (r["at"] != len(p) or r["act"] != 2)):
                raise ValueError("unexpected prefix")
            row = measure(r, name)
            results.append((h, k, row))
            stats.update(row)
        if (
            stats["options"]
            != sum(v.get("draft_options", 0) for v in b["cells"].values())
            or stats["different_w"] != b["credit"].get("draft_win_varies", 0)
            or b["objective"] != name
            or any(k == "second" for k, p in expected.values())
        ):
            raise ValueError("unverified coverage")
    return {
        "history": digest(path),
        "total": aggregate([x for _, _, x in results]),
        "parts": {
            h + "/" + k: aggregate([x for hh, kk, x in results if (hh, kk) == (h, k)])
            for h in HEROES
            for k in ("second", "new")
        },
    }


def main():
    plan = schedule()
    output = {k: extract(k, plan) for k in KEYS}

    def menus(k):
        return json.loads((BASE / k / "train.jsonl").read_text().splitlines()[0])[
            "outcomes"
        ]

    if not menus("full") == menus("terminal") == menus("bridge"):
        raise ValueError("mismatched initial batch")
    Path("results/graph71-windows.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    main()
