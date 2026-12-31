"""Terminal-only credit for productive fights actually cleared, capped per act."""

from joyrm.scratch27 import evaluate as baseline
from joyrm.settled30 import WEIGHTS, credit, scalar, window


def earned(rows):
    best = {act: [] for act in range(1, 4)}
    for act, clear, j in rows:
        if act not in best or type(clear) is not bool or not 0 <= j <= 1:
            raise ValueError("missing or invalid fight")
        if clear:
            best[act].append(j)
    return sum(sum(sorted(scores, reverse=True)[:4]) for scores in best.values()) / 12


def evaluate(game, *, full):
    result = baseline(game)
    evidence = []
    axes = {k: 0.0 for k in WEIGHTS}
    for b in game["bosses"].values():
        v = credit(b, limit=window(b, full))[0]
        for k in axes:
            axes[k] += v[k]
        evidence.append((b["act"], b["cleared"], scalar(v)))
    result["axes"] = {k: v / max(1, len(evidence)) for k, v in axes.items()}
    result["average"] = scalar(result["axes"])
    result["joy"] = earned(evidence)
    return result
