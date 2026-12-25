"""Independent all-action draft audit. Quantify how much PPO sees a rare but useful action."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_counter import BIN, forced
from g32_eval import POLICIES
from g32_rollout import outcome
from v8_collect import digest

ACTORS = {
    "half": Path("runs/g31/fresh/step32"),
    "fresh": Path("runs/g31/fresh/step64"),
    "bridge": POLICIES["bridge"],
}
OPENINGS = range(122502000, 122502256)


def estimate(logits, returns, index):
    score = np.asarray(logits, dtype=float)
    prob = np.exp(score - score.max())
    prob /= prob.sum()
    value = np.asarray(returns, dtype=float)
    adv = value - prob @ value
    rare = prob[index] < 0.01
    best = value[index] > np.delete(value, index).max() + 1e-8
    signal = np.abs(prob * adv)
    return Counter(
        menus=1,
        p=float(prob[index]),
        low=int(rare),
        best=int(best),
        positive=int(adv[index] > 1e-8),
        best_and_low=int(best and rare),
        abs_mass=float(signal.sum()),
        skip_mass=float(signal[index]),
        best_gap=float(value[index] - np.delete(value, index).max()) if best else 0.0,
        advantage=float(adv[index]),
    )


def inspect(job):
    name, h, s = job
    model = ACTORS[name]
    _, g = collect(model, h, s, STREAM)
    pool = [
        x for x in g["picks"] if len(x[2]) > 1 and sum(k == 18 for k, _ in x[2]) == 1
    ]
    if not pool:
        return Counter(no_menu=1)
    menu = Random(s).choice(pool)
    idx = menu[-1]
    factual, forks = forced(h, s, idx, model)
    if factual["picks"] != g["picks"] or factual["bosses"] != g["bosses"]:
        raise ValueError("changed natural trajectory")
    logits = next(x[-1] for x in g["kg"] if x[0] == idx)
    skip = next(i for i, (k, _) in enumerate(menu[2]) if k == 18)
    results = [outcome(x) for x in forks]
    vals = [
        0.5 * (r["joy"] + int(name != "half") * r["won"])
        + int(name == "bridge") * (0.15 * r["elite"] + 0.35 * int(r["acts"] > 0))
        for r in results
    ]
    counts = estimate(logits, vals, skip)
    counts.update(
        actions=len(forks),
        chosen=int(menu[3] == skip),
        wins=sum(r["won"] for r in results),
    )
    return counts


def main(workers):
    stats = {
        "runner": digest(BIN),
        "models": {k: identity(p) for k, p in ACTORS.items()},
    }
    with ThreadPoolExecutor(workers) as pool:
        for k in ACTORS:
            stats[k] = {}
            for h in HEROES:
                data = sum(pool.map(inspect, [(k, h, s) for s in OPENINGS]), Counter())
                stats[k][h] = data
                print(k, h, data, flush=True)
    Path("results/graph32-support.json").write_text(encode(stats) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
