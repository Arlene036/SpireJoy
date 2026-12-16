"""Frozen V4 vs Instinct on identical seeds. No fitting or annotation imports."""

import argparse
import json
import time
from collections import Counter
from statistics import mean

import numpy as np
import torch

from v2_env import ROLES, batch, load, run, store
from v2_signal import V, opt
from v2_train import digest
from v4_data import TEST, D
from v4_signal import summarize
from v4_train import AGENT, actor, fingerprint, restore


def metrics(group):
    observations = [d["observation"] for d in group]
    wins = [r for r in observations if r["win"]]
    offered = Counter()
    chosen = Counter()
    shop = 0
    for d in group:
        shop += d["removes"]
        for options, action in d["offers"]:
            offered.update(set(options))
            chosen[options[action]] += 1
    return {
        "runs": len(group),
        "wins": len(wins),
        "rate": len(wins) / len(group),
        "won_means": {
            k: mean(r[k] for r in wins) if wins else None
            for k in ("size", "proxy", "chain", "quality")
        },
        "skip": chosen["other_18"] / max(1, chosen.total()),
        "shop_removes": shop,
        "first_six_turns": {
            k: sum(r[k] for r in observations)
            for k in ("menus", "eligible", "taken", "linked")
        },
        "picks": {k: [chosen[k], offered[k]] for k in sorted(offered)},
        "human_joy_per_win": None,
        "human_joy_per_run": None,
        "human_learnability": None,
    }


def compare(a, b):
    diffs = [
        int(y["outcome"] == "won") - int(x["outcome"] == "won")
        for x, y in zip(a, b, strict=True)
    ]
    interval = np.quantile(
        np.random.default_rng(419).choice(diffs, (10000, len(diffs))).mean(1),
        [0.025, 0.975],
    )
    shared = [
        len(y["deck"]) - len(x["deck"])
        for x, y in zip(a, b, strict=True)
        if x["outcome"] == y["outcome"] == "won"
    ]
    return {
        "gained": diffs.count(1),
        "lost": diffs.count(-1),
        "rate_difference": mean(diffs),
        "paired_bootstrap95": interval.tolist(),
        "shared_wins": len(shared),
        "size_delta_shared": mean(shared) if shared else None,
    }


def evaluate(n, jobs):
    if not 0 < n <= len(TEST):
        raise ValueError("Invalid panel size")
    torch.set_num_threads(1)
    model = restore()
    stamp = fingerprint(model)
    policy = actor(model)
    sim = digest(AGENT)
    dest = D / "paired" / stamp

    def record(c, s):
        p = load(dest / f"{c}-{s}.gz")
        a, b = p["reference"], p
        for d in (a, b):
            if (d["role"], d["seed"], d["soft"]) != (c, s, False) or len(
                d["events"]
            ) != len(d["trace"]):
                raise ValueError("Mismatched paired runs")
        if (
            p["agent"] != sim
            or p["policy"] != stamp
            or not all(x["selected"] == x["teacher"] for x in a["path"])
        ):
            raise ValueError("Mismatched producer")
        return a, b

    def one(c, s):
        path = dest / f"{c}-{s}.gz"
        if not path.exists():
            p = run(c, s, policy, paired=True, observe=True)
            store(path, dict(p, policy=stamp, agent=sim))
        a, b = record(c, s)
        return c, s, a["outcome"], b["outcome"]

    started = time.monotonic()
    seeds = TEST[:n]
    batch(one, [(c, s) for s in seeds for c in ROLES], jobs)
    out = {"policy": stamp, "agent": sim, "per_role": n}

    def compressed(c, s):
        # Drop token tensors, histories and combat traces before retaining results.
        def compact(d):
            return {
                "observation": summarize(d),
                "outcome": d["outcome"],
                "deck": range(len(d["deck"])),
                "offers": [
                    (
                        [
                            V[opt(p, i)][1] if k == 17 else f"other_{k}"
                            for i, k in enumerate(p["kinds"])
                        ],
                        p["selected"],
                    )
                    for p in d["path"]
                    if p["type"] == 10
                ],
                "removes": sum(
                    p["type"] == 14 and p["kinds"][p["selected"]] == 27
                    for p in d["path"]
                ),
            }

        return tuple(map(compact, record(c, s)))

    for c in ROLES:
        a, b = zip(*(compressed(c, s) for s in seeds), strict=True)
        out[c] = {"instinct": metrics(a), "v4": metrics(b), "paired": compare(a, b)}
        print(c, out[c]["paired"], flush=True)
    print("elapsed", time.monotonic() - started, flush=True)
    (D / f"paired-{n}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    evaluate(args.count, args.jobs)
