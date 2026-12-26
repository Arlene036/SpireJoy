"""Estimate combat-dependent draft effects separately from rollout noise."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g33_fixed import interval
from g44_train import values, weights
from g45_train import bias
from g46_train import paired


def preference(row, arm, second=False):
    return values({**row, "returns": row[arm][4:8] if second else row[arm][:4]})


def best(v):
    x = np.isclose(v, v.max(), rtol=0, atol=1e-9).astype(float)
    return x / x.sum()


def movement(old, new):
    # The policy switch changes both absolute scores and relative draft value.
    delta = new.mean(0) - old.mean(0)
    return delta - delta.mean()


def conflict(a, g):
    mask = weights(a) > 0
    gap = g[:, None] - g[None, :]
    use = mask & (abs(gap) > 1e-6)
    return int(use.sum()), int((use & (gap < 0)).sum())


def analyze(rows, repeat):
    n = Counter()
    effects = defaultdict(list)
    for row in rows:
        a, b = (preference(row, k) for k in ("old", "new"))
        d = movement(a, b)
        g = bias(row)
        n["menus"] += 1
        n["options"] += a.shape[1]
        n["top_disjoint"] += int(best(a.mean(0)) @ best(b.mean(0)) == 0)
        n["same_returns"] += int(np.array_equal(a, b))
        for who, x in [("old", a), ("new", b)]:
            count, oppose = conflict(x, g)
            n[who + "_directional"] += count
            n[who + "_oppose"] += oppose
            n[who + "_strict"] += int((weights(x) > 0).sum())
            n[who + "_active"] += int(np.any(weights(x)))
        n["reversed"] += int(((weights(a) > 0) & (weights(b).T > 0)).sum())
        n["retained"] += int(((weights(a) > 0) & (weights(b) > 0)).sum())
        effects["mean_utility_change"].append((b - a).mean())
        effects["mean_joy_change"].append(
            (row["new"][:4, :, 1] - row["old"][:4, :, 1]).mean()
        )
        effects["mean_clears_change"].append(
            (row["new"][:4, :, 2] - row["old"][:4, :, 2]).mean()
        )
        if not repeat:
            continue
        a2, b2 = (preference(row, k, True) for k in ("old", "new"))
        d2 = movement(a2, b2)
        n["old_noise"] += int(best(a.mean(0)) @ best(a2.mean(0)) == 0)
        n["new_noise"] += int(best(b.mean(0)) @ best(b2.mean(0)) == 0)
        # Each pair of repetitions has independent policy streams, fixed environment.
        effects["cross_moment"].append(d @ d2 / len(d))
        effects["rms_squared_raw"].append(d @ d / len(d))
        effects["policy_specific"].append((best(b.mean(0)) - best(a.mean(0))) @ d2)
        effects["new_policy_gain"].append(
            (best(b.mean(0)) - best(a.mean(0))) @ b2.mean(0)
        )
        effects["old_policy_cost"].append(
            (best(a.mean(0)) - best(b.mean(0))) @ a2.mean(0)
        )
        if np.ptp(g) > 1e-6:
            n["distinct_bias"] += 1
            effects["top_graph_minus_uniform_change"].append(best(g) @ ((d + d2) / 2))
        for who, q, q2 in (("old", a, a2), ("new", b, b2)):
            i, j = np.nonzero(weights(q) > 0)
            adv = q2.mean(0)[i] - q2.mean(0)[j]
            n[who + "_replicated"] += int((adv > 1e-9).sum())
            n[who + "_failed"] += int((adv < -1e-9).sum())
            op = (g[j] - g[i]) > 1e-6
            n[who + "_opposed_replicated"] += int((op & (adv > 1e-9)).sum())
            if len(i):
                effects[who + "_held_out_edge"].append(adv.mean())
    return {"counts": n, "paired": {k: interval(v) for k, v in effects.items()}}


def main():
    out = {}
    for tag in ("panel", "train"):
        rows, meta = paired(tag)
        out[tag] = {
            "meta": meta,
            **{
                h: analyze([r for r in rows if r["hero"] == h], tag == "panel")
                for h in HEROES
            },
        }
        print(tag, encode(out[tag]), flush=True)
        Path("results/graph46-draft.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
