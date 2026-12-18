"""Held public states. Measure attention, chosen cards and responses to changing decks."""

from collections import Counter

import numpy as np

from g4_collect import ROOT as OUT
from g4_data import attach, edges
from g4_eval import LABELS
from g4_fit import gap, weights
from joyrm.joy16 import Joy16RewardModel
from kg_fit import parent, rows_for
from kg_monitor import evaluate, instruments, probabilities
from kg_panel import fixed
from kg_run import ROLES, ROOT, TRAIN, check, digest, write
from kg_run import weights as actors


def learned_pairs():
    seen = set()
    src = check("parent", 0, True)
    judge = Joy16RewardModel()
    for h, hero in enumerate(ROLES):
        for s in TRAIN:
            views, _, _ = rows_for(src, hero, s, 0, judge)
            for x, _ in views[0]:
                rng = np.random.default_rng([h, s, x["index"], 4118])
                seen.update(p for _, p in edges(x, rng))
    return seen


def held(net):
    rows = [
        {
            "key": (ROLES.index(h), s),
            "raw": x,
            "route": 0,
            "bias": np.zeros_like(k),
            "adv": 0.0,
            "weight": 0.0,
        }
        for h, s, _, x, _, k in fixed()
    ]
    _, (ex, meta) = attach(net, rows)
    return ex, meta


def predict(net, ex, meta, seen):
    import torch

    results = {h: Counter() for h in ROLES}
    with torch.no_grad():
        block = net.build_last
        y = gap(weights(block), block.n1(ex)).numpy()
    for (hero, pair), v in zip(meta, y, strict=True):
        r = results[ROLES[hero]]
        r.update(
            n=1,
            right=int(v > 0),
            novel=int(pair not in seen),
            novel_right=int(v > 0 and pair not in seen),
        )
    return results


def movement(a, b, k):
    x, y = a.argmax(1), b.argmax(1)
    row = np.arange(len(x))
    d = k[row, y] - k[row, x]
    cards = (x != 3) & (y != 3) & (x != y)
    mass = probabilities(b) - probabilities(a)
    return {
        "n": len(x),
        "changed": int(sum(x != y)),
        "between": int(sum(cards)),
        "toward": int(sum(cards & (d > 0))),
        "away": int(sum(cards & (d < 0))),
        "tv": float(abs(mass).sum() / 2 / len(x)),
        "delta_K": float((mass * k).sum() / len(x)),
        "skip_delta": int(sum(y == 3) - sum(x == 3)),
    }


def response(shift, k, pairs):
    # Hold all three options fixed, cancel every global card-level logit offset.
    a, b, u, v = np.asarray(pairs).T

    def margin(x):
        return x[a, u] - x[a, v] - x[b, u] + x[b, v]

    y = margin(shift)
    x = margin(k)
    if x.min() <= 0:
        raise ValueError("graph did not change direction")
    return {
        "n": len(a),
        "positive": int((y > 0).sum()),
        "projection": float(y @ x / (x @ x)),
        "mean_margin": float(y.mean()),
    }


def measure(labels=LABELS, dest=OUT / "final.json"):
    import torch

    torch.set_num_threads(4)
    seen = learned_pairs()
    net = parent()
    ex, meta = held(net)
    fn, indices, pairs, k, raw = instruments()
    live = np.concatenate(list(indices.values()))
    if abs(fn(net)[live] - raw[live]).max() > 0.003:
        raise ValueError("changed panel")
    combined = {}
    reference = None
    for label in ("parent", *labels):
        if label != "parent":
            model = ROOT / label
            net.load_state_dict(
                torch.load(model / "joint.pt", map_location="cpu", weights_only=True)[
                    "model"
                ]
            )
            for i, path in enumerate(actors(label)):
                tmp = OUT / f"probe-{i}.e2ew"
                net.export(tmp, i == 1, label, draft=i == 2)
                if digest(tmp) != digest(path):
                    raise ValueError("deployment does not match checkpoint")
                tmp.unlink()
        z = fn(net)
        if label == "edgeplain":
            reference = z
        result = {
            "edges": predict(net, ex, meta, seen),
            "menus": evaluate(z, k, indices, pairs),
        }
        if reference is not None:
            result["vs_plain"] = {
                h: movement(reference[ix], z[ix], k[ix]) for h, ix in indices.items()
            }
        if reference is not None:
            result["response"] = {
                h: response(z - reference, k, pairs[h]) for h in ROLES
            }
        if label == "edgelink":
            anchor = z
        if label in ("edgecontext", "edgereverse", "edge3", "edge6", "edgeperm"):
            result["vs_link"] = {
                h: movement(anchor[ix], z[ix], k[ix]) for h, ix in indices.items()
            }
            result["paired_vs_link"] = {
                h: response(z - anchor, k, pairs[h]) for h in ROLES
            }
        combined[label] = result
        print(label, result["edges"], result.get("vs_plain"), flush=True)
        np.save(OUT / f"{label}.npy", z)
    write(dest, {"n_train_edges": len(seen), "arms": combined})


if __name__ == "__main__":
    measure()
