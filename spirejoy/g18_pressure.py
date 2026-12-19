"""What drives local opposition to the graph? Split all initial rank gradients by result.

For each stream, the signed contribution is linear in the reward difference
before global normalization. Keep that denominator, even for exact cancellation.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix
from g11_eval import wait_for
from g15_fit import ALPHA
from g15_model import signal
from g17_pressure import local, ranking
from g18_collect import OUT, ROLES, TRAIN, WEIGHT, digest, read, write
from g18_data import manifest, receipt
from kg_fit import MASS


def split(prob, ds, rewards, wins):
    if rewards.shape != wins.shape or not np.array_equal(rewards > 0, wins > 0):
        raise ValueError("mismatched outcomes")
    i, j = np.triu_indices(len(prob), 1)
    weights = 0.5 + 0.25 * len(prob) * (prob[i] + prob[j])
    diff = rewards[:, i] - rewards[:, j]
    raw = -ALPHA * 0.25 * (ds[i] - ds[j]) * weights * diff / len(rewards)
    joint = (wins[:, i] * wins[:, j]) > 0
    changed = wins[:, i] != wins[:, j]
    out = ranking(prob, ds, rewards)
    out.update(
        within=raw[joint].sum(),
        survival=raw[changed].sum(),
        both_won=joint.sum(),
        one_won=changed.sum(),
    )
    if not np.isclose(out["within"] + out["survival"], out["rank"], atol=1e-11):
        raise ValueError("lost signed contribution")
    return out


def collect(k, h, column):
    wait_for(receipt(k))
    if manifest(k) != json.loads(receipt(k).read_text())["inputs"]:
        raise ValueError("unverified return")
    folder = OUT / k
    records = json.loads((folder / "labels.json").read_text())
    out = []
    targets = graph()["targets"]
    for s in TRAIN:
        tag = f"{h}-{s}"
        path = folder / (tag + ".gz")
        record = records[tag]
        if record["files"][0] != digest(path):
            raise ValueError("unmatched menu")
        g = read(path)[0]
        row = Counter(reward=record["natural"][column])
        for pick, (idx, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
            if idx != pick[-1]:
                raise ValueError("off by one")
            if len(z) < 2:
                continue
            valid = np.array([t == 17 and str(v) in targets for t, v in pick[2]])
            base, prob, slope, ds = local(
                np.array(raw), signal(np.array(x)), valid, WEIGHT
            )
            np.testing.assert_allclose(prob, np.exp(mix(z)), atol=2e-6, rtol=0)
            row.update(n=1, grad=slope[pick[3]])
            if str(idx) in record["roots"]:
                y = np.array(record["roots"][str(idx)])
                row.update(split(base, ds, y[:, :, column], y[:, :, 0]))
        out.append(row)
    return out


def summarize(rows):
    # Bootstrap by opening. Recompute both the advantage baseline and rank denominator.
    rng = np.random.default_rng(1888)
    n = len(TRAIN)
    sel = np.vstack([np.arange(n), rng.integers(n, size=(5000, n))])

    def get(h, k):
        return np.array([r[k] for r in rows[h]])[sel]

    def tot(h, k):
        return get(h, k).sum(1)

    def interval(x):
        return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]

    mass = sum(tot(h, "mass") for h in ROLES)
    result = {}
    for h in ROLES:
        y = get(h, "reward")
        a = y - y.mean(1, keepdims=True)
        scale = np.sqrt((get(h, "n") * a**2).sum(1) / tot(h, "n"))
        ppo = (
            -0.5
            * MASS[0]
            * (get(h, "grad") * a).sum(1)
            / (tot(h, "n") * np.maximum(scale, 1e-8))
        )
        terms = {
            k: tot(h, k) / mass
            for k in (
                "within",
                "survival",
                "rank",
                "against",
                "toward",
                "agree",
                "reverse",
                "tie",
            )
        }
        terms.update(ppo=ppo, joint=ppo + terms["rank"])
        result[h] = terms
    result["all"] = {k: sum(v[k] for v in result.values()) for k in result[ROLES[0]]}
    return {
        h: {k: interval(x) for k, x in terms.items()} for h, terms in result.items()
    }


if __name__ == "__main__":
    table = {}
    for name, k, col in (
        ("guide", "guide", 2),
        ("pure_same_paths", "guide", 0),
        ("stale", "stale", 2),
        ("win", "win", 0),
    ):
        table[name] = summarize({h: collect(k, h, col) for h in ROLES})
        print(
            name,
            {
                key: np.round(z, 6).tolist()
                for key, z in table[name]["all"].items()
                if key in ("ppo", "joint", "survival", "within")
            },
            flush=True,
        )
    write(Path("results/graph18-pressure.json"), table)
