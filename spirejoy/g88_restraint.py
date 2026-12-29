"""Exploratory take-or-skip audit. Never used for policy selection or reward."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g73_probe import summarize
from g81_gate import predict
from g88_audit import PANEL_FILE, actor, panel
from g88_play import stamp
from v8_collect import digest

ACTORS = ("binary", "base", "middle", "dense", "full", "off", "boost")


def contrast(p, take, returns):
    """Hold conditional card policy fixed, compare with the legal skip."""
    cards = np.asarray(take, bool)
    y = np.asarray(returns)
    if (
        cards.sum() < 2
        or (~cards).sum() != 1
        or y.shape != (2, len(p), 9)
        or not np.isfinite(y).all()
        or not np.isclose(p.sum(), 1)
        or p[cards].sum() <= 0
    ):
        raise ValueError("expected two returns for each option")
    prob = p[cards] / p[cards].sum()
    delta = (y[:, cards, :] * prob[None, :, None]).sum(1) - y[:, ~cards, :][:, 0]
    margin = delta[:, :2].mean(1)
    reject = float(p[~cards][0])
    both_negative = bool(np.all(margin < -1e-8))
    both_positive = bool(np.all(margin > 1e-8))
    return {
        "skip": reject,
        "negative": int(both_negative),
        "positive": int(both_positive),
        "skip_if_negative": reject if both_negative else None,
        "skip_if_positive": reject if both_positive else None,
        "take_minus_skip": float(margin.mean()),
        "next_three": float(delta[:, 4].mean()),
        "boss": float(delta[:, 5].mean()),
        "unrealized_skip": float((1 - reject) * max(0, -margin.mean())),
        "unrealized_take": float(reject * max(0, margin.mean())),
    }


def inspect(k, rows):
    probs = predict(actor(k), rows)
    result = [
        contrast(p, r["take"], r["returns"])
        for p, (r, _) in zip(probs, rows, strict=True)
    ]
    return summarize(result)


def main():
    torch.set_num_threads(1)
    by = {h: panel(h) for h in HEROES}
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "models": {k: stamp(k) for k in ACTORS},
        "results": {h: {k: inspect(k, rows) for k in ACTORS} for h, rows in by.items()},
    }
    Path("results/graph88-restraint.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
