"""Which offers cannot become the top choice just by raising the prior?

Evaluation only. Freeze all visited states and the learned part of each score.
A mapped candidate trails permanently when at least one other mapped candidate
strictly beats its current score and has no smaller slope with respect to lambda.
For the remaining cards intersect the intervals on which they tie or beat each
rival. Upper bounds include ties and allow a different lambda per menu.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g6_run import graph
from g15_model import signal
from g19_run import read
from g21_collect import write
from g21_run import EXTRA, FOLDER, ROLES, TEST, prepare, relation


def reachable(y, v, ordered, i):
    """Can i at least tie all mapped lines for one nonnegative increment?"""
    lower, upper = 0.0, float("inf")
    for j in np.flatnonzero(ordered):
        slope, gap = v[i] - v[j], y[j] - y[i]
        if slope > 0:
            lower = max(lower, gap / slope)
        elif slope < 0:
            upper = min(upper, gap / slope)
        elif gap > 0:
            return False
    return lower <= upper


def one_menu(opts, raw, score, support, action, names, mapped, increment):
    y = np.asarray(score, dtype=float)
    v = np.asarray(support, dtype=float)
    ordered = np.array(mapped, dtype=bool)
    current = int(np.argmax(y))
    base = int(np.argmax(raw))
    if current != action or len(y) != len(v) or len(y) != len(names):
        raise ValueError("misaligned")
    if (not ordered[base] or not ordered[current]) and base != current:
        raise ValueError("outside group")
    # In greedy mode changing lambda preserves the group's maximum. Within
    # the group the additive offset cancels when comparing two candidates.
    new = (
        int(np.argmax(np.where(ordered, y + v * increment, -np.inf)))
        if ordered[current]
        else current
    )
    for name in set(names) - {None}:
        idx = [j for j, n in enumerate(names) if n == name]
        if names[current] == name:
            reason = "selected"
        elif opts[current][0] == 18:
            reason = "skip"
        elif not ordered[current] or not all(ordered[idx]):
            reason = "outside"
        elif all(np.any(ordered & (y > y[j] + 1e-5) & (v >= v[j])) for j in idx):
            reason = "dominated"
        elif any(reachable(y, v, ordered, j) for j in idx):
            reason = "possible"
        else:
            reason = "blocked"
        if names[new] == name and reason not in ("selected", "possible"):
            raise ValueError("inconsistent crossing")
        yield (
            name,
            Counter(
                {reason: 1},
                menus=1,
                prior_double=int(names[new] == name),
                off=int(names[base] == name),
                positive=int(max(v[idx]) > 0),
                more_support=int(max(v[idx]) > v[current] + 1e-6),
            ),
        )


def audit(h, seeds, weight):
    names = load_vocab()
    registry = graph()["targets"]
    stats = defaultdict(Counter)
    for seed in seeds:
        (game,) = read(FOLDER / "guide" / f"{h}-{seed}.gz")
        for p, q in zip(game["picks"], game["kg"], strict=True):
            _, _, opts, c, i = p
            j, _, shift, raw, x, z = q
            np.testing.assert_allclose(np.add(raw, shift), z, atol=1e-5)
            if i != j:
                raise ValueError("context")
            options = [
                names[v][1].removesuffix("_CARD") if k == 17 else None for k, v in opts
            ]
            valid = [k == 17 and str(v) in registry for k, v in opts]
            for name, r in one_menu(
                opts,
                raw,
                z,
                signal(np.asarray(x, dtype=np.float32)),
                c,
                options,
                valid,
                weight,
            ):
                stats[name].update(r)
    for cell in stats.values():
        if (
            sum(
                cell[label]
                for label in (
                    "selected",
                    "skip",
                    "outside",
                    "dominated",
                    "blocked",
                    "possible",
                )
            )
            != cell["menus"]
        ):
            raise ValueError("incomplete explanations")
    return stats


def main(small):
    weight = relation("guide")["lambda"]
    out = {
        "lambda": weight,
        "lock": prepare("guide"),
        "runs_per_role": len(EXTRA if small else TEST),
    }
    for h in ROLES:
        out[h] = audit(h, EXTRA if small else TEST, weight)
    suffix = "-subset" if small else ""
    dest = Path(f"results/graph21{suffix}.json")
    if dest.is_file():
        ref = json.loads(dest.read_text())
        if ref["locks"]["guide"] != out["lock"]:
            raise ValueError("wrong actor")
        for h in ROLES:
            for name, cell in ref["cells"]["guide"][h]["picks"].items():
                r = out[h][name]
                if cell != [r["selected"], r["menus"]]:
                    raise ValueError((h, name, cell, r))
    write(Path(f"results/graph21-offers{suffix}.json"), out)


if __name__ == "__main__":
    main("--small" in sys.argv)
