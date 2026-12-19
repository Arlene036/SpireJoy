"""First-update sensitivity to a virtual shift in graph weight.

The collector logged pre-temperature scores and the exact behavior mixture.
Keep samples, old probabilities, advantages and ranking references fixed.
Only the draft route reads the direct prior. KL has zero derivative at equality.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix
from g15_fit import ALPHA
from g15_model import signal
from g16_conflict import change, softmax
from g17_collect import DATA, OUT, ROLES, TRAIN, WEIGHT, digest, read, write
from g17_data import LABELS, split_rows
from g17_fit import RECEIPT, signed_payoff
from kg_fit import MASS
from v9_data import decode


def local(raw, u, valid, weight):
    """Derivative of each log behavior probability and pre-exploration score."""
    base, p, dp = change(raw, u, valid, weight)
    ds = np.zeros(len(raw))
    if valid.any():
        v = u[valid]
        q = softmax((raw[valid] + weight * v) / 1.5)
        ds[valid] = (v - q @ v) / 1.5
    return base, p, dp / p, ds


def ranking(p, ds, returns):
    i, j = np.triu_indices(len(p), 1)
    deltas = returns[:, i] - returns[:, j]
    advantage = deltas.mean(0)
    # One direction per unequal pair. At initialization, softplus'(0) = 1/2.
    weights = np.abs(advantage) * (0.5 + 0.25 * len(p) * (p[i] + p[j]))
    pressure = -ALPHA * 0.25 * np.sign(advantage) * (ds[i] - ds[j]) * weights
    strict = (np.abs(deltas) > 1e-8).all(0)
    agree = strict & (np.prod(deltas, axis=0) > 0)
    return Counter(
        mass=weights.sum(),
        rank=pressure.sum(),
        agree=weights[agree].sum(),
        reverse=weights[strict & ~agree].sum(),
        tie=weights[~strict].sum(),
        against=pressure[pressure > 0].sum(),
        toward=pressure[pressure < 0].sum(),
    )


def read_rows(role, records, targets):
    output = []
    for seed in TRAIN:
        f = DATA / f"{role}-{seed}.gz"
        path = LABELS / (f.stem + ".json")
        b = f.with_suffix(".bin")
        info = json.loads(path.read_text())
        if records[f.stem] != digest(path) or info["inputs"] != [digest(f), digest(b)]:
            raise ValueError("unverified input")
        g, *lines = read(f)
        roots = {int(k): np.asarray(v) for k, v in info["roots"].items()}

        def parse(game, targets=targets):
            for choice, kg in zip(game["picks"], game["kg"], strict=True):
                _, _, offers, action, index = choice
                i, _, _, raw, x, z = kg
                if i != index:
                    raise ValueError("unaligned draft")
                if len(z) > 1:
                    yield i, offers, action, raw, x, z

        def terms(a, raw, x, z, offers, targets=targets):
            mask = np.array([k == 17 and str(v) in targets for k, v in offers])
            base, p, slope, ds = local(np.array(raw), signal(np.array(x)), mask, WEIGHT)
            np.testing.assert_allclose(p, np.exp(mix(z)), atol=2e-6, rtol=0)
            return base, slope[a], ds

        natural, suffix, pairs = [], [], []
        for i, opts, a, raw, x, z in parse(g):
            p, d, ds = terms(a, raw, x, z, opts)
            natural.append(d)
            if i in roots:
                pairs.append((p, ds, roots[i]))
        if len(pairs) != len(roots):
            raise ValueError("unmatched labels")
        for sub, rows in split_rows(lines, decode(b)):
            key, _, r, chosen, _ = sub["fork"]
            delta = signed_payoff(roots[key], r, chosen)
            sampled = {
                row["index"]
                for row in rows
                if row["dtype"] == 10 and row["n_classes"] > 1
            }
            for i, opts, a, raw, x, z in parse(sub):
                if i in sampled:
                    _, d, _ = terms(a, raw, x, z, opts)
                    suffix.append((d, delta))
        if len(suffix) != info["counts"]["draft"]:
            raise ValueError("missing suffix decisions")
        output.append((info["natural"], natural, suffix, pairs))
    return output


def measure(rows, column):
    # Equal mass for the two heroes and a separate RMS in each sample source.
    returns = np.array([r[column] for r, *_ in rows])
    n = np.array([len(a) for _, a, *_ in rows])
    scale = np.sqrt(np.average((returns - returns.mean()) ** 2, weights=n))
    adv = (returns - returns.mean()) / max(scale, 1e-8)
    extra = [y[column] for _, _, sub, _ in rows for _, y in sub]
    rms = max(1e-8, np.sqrt(np.mean(np.square(extra))))
    by_seed = []
    for v, (_, nat, sub, pairs) in zip(adv, rows, strict=True):
        stats = Counter(
            natural=-0.5 * MASS[0] * v * sum(nat) / n.sum(),
            suffix=-0.5
            * MASS[0]
            * sum(d * y[column] for d, y in sub)
            / (rms * len(extra)),
        )
        for p, ds, y in pairs:
            stats.update(ranking(p, ds, y[:, :, column]))
        by_seed.append(stats)
    return by_seed


def combine(stats):
    pooled = Counter()
    for records in stats.values():
        for row in records:
            pooled.update(row)
    if not np.isclose(
        pooled["mass"], pooled["agree"] + pooled["tie"] + pooled["reverse"]
    ):
        raise ValueError("partition")
    result = {}
    for h, records in {**stats, "all": [pooled]}.items():
        row = Counter()
        for r in records:
            row.update(r)
        here = {
            k: float(row[k] / pooled["mass"]) for k in ("rank", "against", "toward")
        }
        here.update(
            {k: float(row[k] / row["mass"]) for k in ("agree", "reverse", "tie")}
        )
        here.update({k: float(row[k]) for k in ("natural", "suffix")})
        here["joint"] = (here["natural"] + here["suffix"]) / 2 + here["rank"]
        here["no_suffix"] = here["natural"] + here["rank"]
        result[h] = here
    return result


if __name__ == "__main__":
    receipt = json.loads(RECEIPT.read_text())
    log = OUT / "receipts.json"
    if digest(log) != receipt["records"]:
        raise ValueError("different labels")
    samples = {
        h: read_rows(h, json.loads(log.read_text()), graph()["targets"]) for h in ROLES
    }
    out = {}
    for key, col in (("guide", 2), ("win", 0)):
        out[key] = combine({h: measure(rows, col) for h, rows in samples.items()})
        print(key, out[key]["all"])
    write(
        Path("results/graph17-pressure.json"),
        {"training": digest(RECEIPT), "components": out},
    )
