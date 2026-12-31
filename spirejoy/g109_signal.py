"""Can a distribution corrected on two streams outperform its teacher on stream three?"""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g90_opportunities import prob
from g97_nav import probabilities
from g100_bank import FIELDS
from g102_bank import INDEX as HOLD
from g102_bank import read as unseen
from g109_bank import INDEX, read
from g109_play import ARMS, CELLS, folder, stamp
from g109_train import advantage, targets
from v8_collect import digest


def estimate(items, x, y):
    effects = []
    top = []
    tv = []
    for dist, returns in items:
        a, b = dist[x], dist[y]
        if min(a.min(), b.min()) < 0 or max(abs(a.sum() - 1), abs(b.sum() - 1)) > 2e-6:
            raise ValueError("not a distribution")
        effects.append((a - b) @ returns)
        tv.append(float(np.abs(a - b).sum() * 0.5))
        if a.argmax() != b.argmax():
            top.append(returns[a.argmax()] - returns[b.argmax()])

    def report(v):
        return {k: paired(t) for k, t in zip(FIELDS[:-1], np.array(v).T, strict=True)}

    return {
        "flips": len(top),
        "tv": paired(tv),
        "value": report(effects),
        "if_flipped": report(top) if top else None,
    }


def alignment(items):
    """Net change along target direction, with one vote per changed menu."""
    rows = []
    for p, y in items:
        t = p["adjusted"] - p["soft"]
        d = p["full"] - p["local"]
        if abs(t).sum() < 1e-7:
            continue
        # Score changes against the direction only, independent of target strength.
        inc = t > 0
        rows.append([t[inc].sum(), d[inc].sum(), float(d[inc].sum() > 0), d @ y[:, 4]])
    if not rows:
        return {"changed": 0}
    return {
        "changed": len(rows),
        **{
            k: paired(x)
            for k, x in zip(
                ("target", "learned", "fraction_positive", "three"),
                np.array(rows).T,
                strict=True,
            )
        },
    }


def summary(rows, pred, hold=False):
    counts = Counter()
    items = []
    for r, p in zip(rows, pred, strict=True):
        n = r["n_classes"]
        y = r["returns"]
        counts.update(menus=1, actions=n, branches=n * 3)
        if not (y[:, :, 6] == 1).all():
            counts.update(censored=1)
            continue
        d = advantage(y[:2])
        uniform = np.full(n, 1 / n)
        local = prob(targets(r, "local").astype(float))
        full = prob(targets(r, "full").astype(float))
        teacher = prob(0.30 * r["logits"].astype(float))
        counts.update(
            corrected=int(np.ptp(d) > 1e-7),
            different=int(np.ptp(y[2, :, 4]) > 0),
            clip=int((abs(d) == 3).sum()),
            winner=int(y[2, :, 0].sum()),
        )
        if hold:
            outcome = y[:, :, :6].mean(0)
        else:
            outcome = y[2, :, :6]
        # The baseline and adjusted teachers use only the first two streams.
        # Teacher diagnostics are only valid against the unused third stream.
        items.append(
            (
                p
                | {
                    "soft": local,
                    "adjusted": full,
                    "teacher": teacher,
                    "uniform": uniform,
                },
                outcome,
            )
        )
    pairs = [
        ("teacher", "uniform"),
        ("teacher", "practice"),
        ("local", "control"),
        ("full", "control"),
        ("full", "local"),
        ("full", "practice"),
    ]
    if not hold:
        pairs.extend([("adjusted", "soft"), ("adjusted", "teacher")])
    return {
        "counts": counts,
        "alignment": alignment(items) if not hold else None,
        "effects": {x + "-" + y: estimate(items, x, y) for x, y in pairs},
    }


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    train, held = read(), unseen()
    if {r["opening"] for r in train} & {r["opening"] for r in held}:
        raise ValueError("known state in held panel")
    actors = ("practice", *CELLS)
    out = {
        "source": digest(Path(__file__)),
        "train": digest(INDEX),
        "held": digest(HOLD),
        "actors": {k: stamp(k) for k in actors},
    }
    for key, rows in [("known", train), ("unseen", held)]:
        scores = {k: probabilities(read_net(folder(ARMS[k])), rows) for k in actors}
        out[key] = {}
        for h in HEROES:
            ids = [i for i, r in enumerate(rows) if r["hero"] == h]
            out[key][h] = summary(
                [rows[i] for i in ids],
                [{k: v[i] for k, v in scores.items()} for i in ids],
                key == "unseen",
            )
    Path("results/graph109-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
