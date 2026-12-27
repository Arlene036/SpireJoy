"""Paired diagnostic on the actual training choices. These are not held-out games."""

import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g62_schedule import stamp
from g70_play import BASE, KEYS, PRE, STEPS
from g70_schedule import schedule
from v8_collect import digest


def columns(rows):
    return [fmean(x) for x in zip(*rows, strict=True)]


def transfer(scores, hold):
    # Compare the maximizing actions to drawing uniformly at this same menu.
    # Ties share credit. Outcomes on the last two streams never determine this subset.
    chosen = [
        y
        for x, y in zip(scores, hold, strict=True)
        if isclose(x, max(scores), abs_tol=1e-12)
    ]
    return fmean(chosen) - fmean(hold)


def study(r):
    y = r["won"]
    j = r["joy"]
    if (
        len(y) != 5
        or len(j) != 5
        or r["n"] < 2
        or not 0 <= r["chosen"] < r["n"]
        or any(len(row) != r["n"] for row in y + j)
        or any(x not in (0, 1) for row in y for x in row)
        or any(not 0 <= x <= 1 for row in j for x in row)
    ):
        raise ValueError("invalid outcome matrix")
    first = y[0]
    rest = columns(y[1:])
    w = columns(y)
    both = [
        [0.5 * (a + b) for a, b in zip(x, z, strict=True)]
        for x, z in zip(y, j, strict=True)
    ]
    d = Counter(
        menus=1,
        options=r["n"],
        rollouts=5 * r["n"],
        wins=sum(map(sum, y)),
        first=int(len(set(first)) > 1),
        avg=int(len(set(w)) > 1),
        new=int(len(set(first)) == 1 and len(set(w)) > 1),
        lost=int(len(set(first)) > 1 and len(set(w)) == 1),
    )
    if d["first"]:
        delta = fmean(b for a, b in zip(first, rest, strict=True) if a) - fmean(
            b for a, b in zip(first, rest, strict=True) if not a
        )
        d["supported" if delta > 0 else "reversed" if delta < 0 else "tie"] += 1
    for key, a in (("W", y), ("J", j), ("joint", both)):
        hold = columns(a[-2:])
        for n in (1, 3):
            d[f"{key}_{n}_gain"] = transfer(columns(a[:n]), hold)
    return d


def summarize(data):
    z = Counter()
    for r in data:
        z.update(study(r))
    for k in z:
        if k.endswith("_gain"):
            z[k] /= z["menus"]
    if (
        z["avg"] != z["first"] + z["new"] - z["lost"]
        or z["first"] != z["supported"] + z["reversed"] + z["tie"]
    ):
        raise ValueError("wrong totals")
    z["prefixes"] = len({r["prefix"] for r in data})
    return z


def extract(key, plan):
    path = BASE / key / "train.jsonl"
    batches = list(map(json.loads, path.read_text().splitlines()))
    out = []
    for i, b in enumerate(batches, PRE):
        jobs = [(j, t) for j, t in enumerate(plan[i]) if t[2] in ("last", "earlier")]
        for (idx, (h, s, t, p, _)), r in zip(jobs, b["replicas"], strict=True):
            if (r["hero"], r["opening"], r["phase"], r["index"], r["stream"]) != (
                h,
                s,
                t,
                len(p),
                7065000 + 32 * i + 2 * idx,
            ):
                raise ValueError("unexpected restart")
            summary = study(r)
            cell = b["cells"][h + "/" + t]
            target = summary["wins"] / 5 if key != "single" else sum(r["won"][0])
            if (
                not isclose(cell["fork_wins"], target)
                or cell["fork_different"]
                != summary["first" if key == "single" else "avg"]
                or cell["draft_options"] != r["n"]
                or cell["draft"] != 1
            ):
                raise ValueError("training counters disagree")
            out.append({"step": i + 1, "prefix": stamp([h, s, p]), **r})
    if len(out) != 4 * (STEPS - PRE):
        raise ValueError("incomplete training")
    return {
        "history": digest(path),
        "rows": out,
        "total": summarize(out),
        "parts": {
            h + "/" + p: summarize(
                [r for r in out if r["hero"] == h and r["phase"] == p]
            )
            for h in HEROES
            for p in ("last", "earlier")
        },
    }


def main():
    plan = schedule()
    report = {k: extract(k, plan) for k in KEYS}
    first = report["full"]["rows"][:4]
    for k, x in report.items():
        if [r["prefix"] for r in x["rows"]] != [
            r["prefix"] for r in report["full"]["rows"]
        ]:
            raise ValueError("unmatched schedules")
        if k == "single" and x["rows"][:4] != first:
            raise ValueError("different starting policy or streams")
        print(k, x["total"])
    Path("results/graph70-repeats.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
