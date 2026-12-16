"""Frozen Instinct + concept adapter. Training and evaluation use disjoint seeds."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from scipy.special import expit

from arena import CHARS, ONLINE, TEST, TRAIN, batch
from metrics import measure
from policy import features, pick, preference, top_two, warm_start

MODELS = Path("models")


def save(key, obj):
    MODELS.mkdir(exist_ok=True)
    (MODELS / f"{key}.json").write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    )


def adapter(weights, mode):
    digest = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    return (lambda c, p, rng: pick(weights[c], p, mode, rng)), digest


def reward(d):
    return int(d["outcome"] == "won") + 0.75 * int(measure(d)["fun"])


def update(w, ds):
    # REINFORCE with leave-one-out return baseline, gamma=1 over reward choices.
    g = Counter()
    total = sum(map(reward, ds))
    for d in ds:
        r = reward(d)
        advantage = r - (total - r) / (len(ds) - 1)
        for p in d["picks"]:
            pair = top_two(p)
            if len(pair) < 2:
                continue
            a, b = pair
            delta = (
                (int(p["selected"] == b) - expit(preference(w, p)))
                * advantage
                / len(ds)
            )
            f = list(features(p, 8))
            for j in f[b]:
                g[j] += delta
            for j in f[a]:
                g[j] -= delta
    norm = math.sqrt(sum(x * x for x in g.values()))
    new = w.copy()
    for j, x in g.items():
        new[j] = float(w.get(j, 0) + 0.18 * x / max(1, norm))
    return new, {
        "mean_return": total / len(ds),
        "gradient_norm": norm,
        "wins": sum(d["outcome"] == "won" for d in ds),
        "fun": sum(measure(d)["fun"] for d in ds),
    }


def train():
    data = batch(TRAIN, {m: (None, "") for m in ["teacher", "explore"]})
    log = {}
    for width in (4, 8):
        w = {}
        for c in CHARS:
            w[c], log[f"cb{width}-{c}"] = warm_start(
                [d for d in data if d["char"] == c], width
            )
        save(f"cb{width}", w)
    for i in range(2):
        samples = batch(
            ONLINE[i * 12 : (i + 1) * 12], {f"online{i}": adapter(w, "sample")}
        )
        for c in CHARS:
            w[c], log[f"rl{i}-{c}"] = update(
                w[c], [d for d in samples if d["char"] == c]
            )
        save(f"rl{i}", w)
        save("training", log)


MODES = ["teacher", "joint", "strong", "warm", "cb4", "cb8"]


def evaluate(modes):
    policies = {}
    for m in modes:
        if m == "teacher":
            policies[m] = (None, "")
            continue
        k = m if m in ("cb4", "cb8") else "cb8" if m == "warm" else "rl1"
        policies[m] = adapter(json.loads((MODELS / f"{k}.json").read_text()), m)
    return batch(TEST, policies)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "eval":
        evaluate(sys.argv[2:] or MODES)
    else:
        raise SystemExit("usage: study.py train | eval [modes]")
