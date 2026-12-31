"""Matched-state audit of the reward order on independent continuations. No training targets."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, encode
from g65_panel import paired
from g110_deep import read
from g110_hold import ARMS, one, path, tasks
from v8_collect import digest


def compare(rows):
    """Each unordered pair with a clear and a loss gets one vote within its prefix."""
    votes = []
    for a, b in combinations(rows, 2):
        if a[2] == b[2] or min(a[6], b[6]) != 1:
            continue
        win, loss = (a, b) if a[2] else (b, a)
        if loss[0]:
            raise ValueError("run won after loss")
        delta = (win[0] + win[1] - loss[0] - loss[1]) / 2
        votes.append(
            {
                "worse": int(delta < -1e-7),
                "tie": int(abs(delta) <= 1e-7),
                "delta": delta,
                "joy_change": win[1] - loss[1],
                "window_change": win[5] - loss[5],
                "either_won": int(win[0]),
                "progress": (sum(win[2:5]) - sum(loss[2:5])) / 3,
            }
        )
    if not votes:
        return None
    return {k: mean(a[k] for a in votes) for k in votes[0]} | {"pairs": len(votes)}


def summarize(d, h):
    bins = defaultdict(list)
    total = 0
    for (hero, s, t), rows in d.items():
        if hero == h and t in ("first", "late"):
            total += 1
            x = compare(rows)
            if x is not None:
                bins[s].append(x)
    eligible = [a for v in bins.values() for a in v]
    out = {
        "states": total,
        "eligible": len(eligible),
        "openings": len(bins),
        "pairs": sum(x["pairs"] for x in eligible),
        "reversed": sum(x["worse"] > 0 for x in eligible),
    }
    if eligible:
        out["means"] = {
            k: paired([mean(v[k] for v in items) for items in bins.values()])
            for k in eligible[0]
            if k != "pairs"
        }
    return out


def report():
    jobs = tasks(read(True))
    result = {
        "source": digest(Path(__file__)),
        "files": {k: digest(path(k)) for k in ARMS},
        "by_actor": {},
    }
    for k in ARMS:
        data = one(k, jobs)
        result["by_actor"][k] = {h: summarize(data, h) for h in HEROES}
    return result


if __name__ == "__main__":
    Path("results/graph110-conflict.json").write_text(encode(report()) + "\n")
