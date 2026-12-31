"""Separate the signal for clearing the next fight from the signal for finishing a run."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g101_validation import leave_out
from g102_bank import INDEX, read
from v8_collect import digest


def contrasts(y):
    """Hold out one replay per action before selecting actions or diagnosing conflict."""
    gains = leave_out(y)
    # [(J+W), next battle, three battles] minus the same uniform policy.
    deltas = gains[1] - gains[0]
    disagreement = []
    advantage = []
    for omit in range(len(y)):
        train = np.delete(y, omit, axis=0).mean(0)
        score = train[:, 0] + train[:, 1]
        clear = train[:, 2]
        p = score >= score.max() - 1e-7
        q = clear >= clear.max() - 1e-7
        if np.any(p & q):
            continue
        disagreement.append(omit)
        advantage.append(y[omit, q, :3].mean(0) - y[omit, p, :3].mean(0))
    return (
        gains,
        deltas,
        len(disagreement),
        np.mean(advantage, axis=0) if advantage else None,
    )


def summarize(rows):
    def stats(arr):
        return {
            name: paired(x)
            for name, x in zip(("win", "J", "clear", "through"), np.stack(arr).T)
        }

    y = [r["returns"] for r in rows if r["returns"][:, :, 6].all()]
    evaluated = [contrasts(x) for x in y]
    if not y:
        raise ValueError("empty panel")
    subset = [row[-1] for row in evaluated if row[-1] is not None]
    return {
        "n": len(y),
        "excluded": len(rows) - len(y),
        "W_signal": sum(int(np.ptp(r[:, :, 0].mean(0)) > 0) for r in y),
        "ranking": {
            k: stats([r[0][j] for r in evaluated])
            for j, k in enumerate(("terminal", "next", "three"))
        },
        "next_minus_terminal": stats([r[1] for r in evaluated]),
        "no_overlap": sum(r[2] for r in evaluated),
        "roots": len(subset),
        "when_disjoint": stats(subset) if subset else None,
    }


if __name__ == "__main__":
    data = read()
    result = {
        "source": digest(Path(__file__)),
        "index": digest(INDEX),
        "reader": digest(Path("g101_validation.py")),
        "groups": {
            k: summarize([r for r in data if k in ("all", r["hero"], r["room"])])
            for k in ("all", *HEROES, "elite", "boss", "monster")
        },
    }
    Path("results/graph102-alignment.json").write_text(encode(result) + "\n")
