"""How much of the archived advantage can actually distinguish wins from defeats?"""

from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g117_replay import N, gather
from v8_collect import digest


def profile(rows):
    histogram = Counter()
    counts = Counter()
    for s, a in rows:
        trials = a["standard"]
        w = np.array([t["clear"] for t in trials], float)
        joy = np.array([t["joy"] for t in trials])
        n = np.array([len(t["offsets"]) for t in trials])
        if len(trials) != N or not set(w).issubset({0, 1}):
            raise ValueError("missing trials")
        m = int(w.sum())
        histogram[str(m)] += 1
        diff = 0 < m < N
        counts["states"] += 1
        counts["boss"] += int(s["room"] == "boss")
        counts["mixed"] += int(diff)
        counts["mixed_boss"] += int(diff and s["room"] == "boss")
        counts["mixed_decisions"] += int(n.sum()) if diff else 0
        counts["decisions"] += int(n.sum())
        dw = 0.7 * (w - w.mean()) * N / (N - 1)
        dj = 0.3 * (joy - joy.mean()) * N / (N - 1)
        counts["clear_mass"] += float(n @ np.abs(dw))
        counts["joy_mass"] += float(n @ np.abs(dj))
        counts["all_mass"] += float(n @ np.abs(dw + dj))
        if not diff:
            counts["joy_only_mass"] += float(n @ np.abs(dj))
    if not counts["all_mass"]:
        raise ValueError("zero signal")
    return {
        "clear_histogram": histogram,
        "totals": counts,
        "joy_only_fraction": counts["joy_only_mass"] / counts["all_mass"],
    }


def report():
    rows = gather("train", ("standard",), 0)
    return {
        "code": digest(Path(__file__)),
        **{h: profile([(s, d) for s, d in rows if s["hero"] == h]) for h in HEROES},
    }


if __name__ == "__main__":
    result = report()
    Path("results/graph117-bank.json").write_text(encode(result) + "\n")
    print(result)
