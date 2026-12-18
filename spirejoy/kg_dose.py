"""Isolate the graph's card-ranking effect on a common panel, holding skip fixed."""

import json
from pathlib import Path

import numpy as np

from kg_monitor import probabilities
from kg_run import ROLES, ROOT, write


def separate(z, k, scale, temp=1.0):
    """Keep total probability of taking a card unchanged. Skip is the last option."""
    out = z / temp
    cards = out[:, :-1]
    new = cards + scale * k[:, :-1] / temp
    correction = np.logaddexp.reduce(new, axis=1) - np.logaddexp.reduce(cards, axis=1)
    result = out.copy()
    result[:, :-1] = new - correction[:, None]
    return result


def sensitivity(z, k, scale):
    old = z.argmax(1)
    new = (z + scale * k).argmax(1)
    c = (z[:, :-1] + scale * k[:, :-1]).argmax(1)
    eligible = old != z.shape[1] - 1
    p = probabilities(z / 1.5)
    q = probabilities((z + scale * k) / 1.5)
    separated = probabilities(separate(z, k, scale, 1.5))
    if not np.allclose(p[:, -1], separated[:, -1], atol=1e-7):
        raise ValueError("changed skip probability")
    return {
        "count": len(z),
        "take": int(eligible.sum()),
        "changed": int((old != new).sum()),
        "skip_to_card": int(((old != new) & ~eligible).sum()),
        "reranked": int(((old != c) & eligible).sum()),
        "skip_before": float(p[:, -1].mean()),
        "skip_after": float(q[:, -1].mean()),
        "skip_split": float(separated[:, -1].mean()),
        "split_tv": float(abs(p - separated).sum(1).mean() / 2),
    }


def sweep():
    rows = json.loads((ROOT / "panel.json").read_text())
    data = {}
    for i, name in enumerate(("plain", "guided", "strong", "ranked")):
        fit = json.loads((ROOT / name / "summary.json").read_text())
        data[name] = {}
        for h, role in enumerate(ROLES):
            subset = [r for r in rows if r[0] == h]
            z = np.array([r[7][i] for r in subset])
            k = np.array([r[6] for r in subset])
            if np.any(k[:, -1]) or (z.shape != k.shape) or z.shape[1] != 4:
                raise ValueError("bad options")
            curves = [sensitivity(z, k, l) for l in range(4)]
            checks = (
                fit.get("monitor")
                or json.loads((ROOT / "monitor.json").read_text())["steps"][name]
            )
            if curves[1]["changed"] != checks[-1][role]["direct_switch"]:
                raise ValueError("fixed panel mismatch")
            data[name][role] = curves
    write(Path("results/graph-dose.json"), data)


if __name__ == "__main__":
    sweep()
