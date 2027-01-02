"""Measure what fraction of the requested probability shift the policy actually makes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import g136_diagnostics as diagnostics
import g136_play as play
import g136_train as train
from g26_eval import encode
from g76_train import read_net
from v8_collect import digest

CUTOFF = 0.001


def components(t, model):
    """Generalized KL by action. Every term is nonnegative, including zero targets."""
    if (
        any(
            x.ndim != 1
            or not np.all(np.isfinite(x))
            or (x < 0).any()
            or not np.isclose(x.sum(), 1)
            for x in (t, model)
        )
        or model.shape != t.shape
    ):
        raise ValueError("invalid probabilities")
    a = t / t.sum()
    b = model / model.sum()
    if (b == 0).any():
        raise ValueError("empty model support")
    result = b - a
    mask = a > 0
    result[mask] += a[mask] * (np.log(a[mask]) - np.log(b[mask]))
    return np.maximum(result, 0)


def measures(row):
    t = row["targets"]["full"].double().numpy()
    t = t / t.sum()
    p = row["dist"]["guard"]
    raw = row["dist"]["guard0"]
    q = row["dist"]["reverse"]
    rare = p < CUTOFF
    reduced = rare & (raw >= CUTOFF)
    before = components(t, p)
    after = components(t, q)
    requested = (t - p).clip(min=0)
    matched = np.minimum(requested, (q - p).clip(min=0))
    return {
        "kl_before": float(before.sum()),
        "kl_after": float(after.sum()),
        "kl_after_rare": float(after[rare].sum()),
        "kl_after_reduced": float(after[reduced].sum()),
        "requested": float(requested.sum()),
        "matched": float(matched.sum()),
        "requested_rare": float(requested[rare].sum()),
        "matched_rare": float(matched[rare].sum()),
        "actual": float((q - p).clip(min=0).sum()),
    }


def main():
    torch.set_num_threads(1)
    tr = json.loads(train.OUT.read_text())
    if tr["inputs"] != train.origin():
        raise ValueError("drift")
    actors = {k: play.stamp(k) for k in ("guard", "reverse", "local", "soft")}
    models = {
        k: read_net(play.folder(play.ARMS[k])).requires_grad_(False) for k in actors
    }
    a, b = [models[k].state_dict() for k in ("reverse", "local")]
    if a.keys() != b.keys():
        raise ValueError("model mismatch")
    doc = {
        "actors": actors,
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g136_pressure.py",
                "g136_diagnostics.py",
                "g136_train.py",
                train.OUT,
                train.bank.mark("train"),
                train.bank.mark("hold"),
            )
        },
        "cutoff": CUTOFF,
        "tensors": len(a),
        "equal_tensors": sum(torch.equal(a[k], b[k]) for k in a),
    }
    for part in ("train", "hold"):
        data, _ = train.load(part, models["guard"])
        train.label(data, tr["scale"])
        diagnostics.predict(models, data)
        bins = defaultdict(list)
        for row in data:
            key = row["hero"] + "/" + row["role"]
            stats = measures(row)
            for g in (key, key + "/" + row["tag"]):
                bins[g].append((row["opening"], stats))
        doc[part] = {g: diagnostics.aggregate(v) for g, v in bins.items()}
        print(part, len(data))
    Path("results/graph136-pressure.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
