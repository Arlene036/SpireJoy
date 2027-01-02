"""Post-fit diagnostic. Would the initial loss weaken the graph even under null labels?"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_train as train
from g26_eval import encode
from g27_graph import COEFS
from g76_train import read_net
from g129_objective import distribution
from g134_diagnostics import aggregate
from g134_target import move
from v8_collect import digest


def derivative(p, target, cards, g):
    """d KL(target || p_alpha) / d alpha. Vary only the fixed rank strength."""
    p = p[cards]
    t = target[cards]
    return float((p * (t.sum() / p.sum()) - t) @ g[cards] / 0.35)


def measure(q, p, cards, g, scale):
    ids = np.flatnonzero(cards)
    if len(ids) < 2 or np.ptp(g[ids]) < 1.0e-6:
        return None
    # Preserve every card continuation as a group. Rotate only their
    # assignment to the offered cards, including the identity once.
    values = []
    for shift in range(len(ids)):
        y = q.copy()
        y[:, ids] = q[:, np.roll(ids, shift)]
        anchor, support, w = distribution(y, p, scale)
        a = derivative(p, move(p, anchor), cards, g)
        b = derivative(p, move(p, support), cards, g)
        values.append((a, b, w))
    v = np.asarray(values)
    a, b, w = v[0]
    perm = v.mean(0)
    return {
        "gradient": float(b),
        "anchor_only": float(a),
        "support_extra": float(b - a),
        "null": float(perm[1]),
        "null_anchor": float(perm[0]),
        "observed_minus_null": float(b - perm[1]),
        "positive": float(b > 1.0e-7),
        "negative": float(b < -1.0e-7),
        "extra_target_active": float(w > 0),
        "card_returns_differ": float(np.ptp(q[:, ids].mean(0)) > 1.0e-7),
    }


def saturation(q):
    """Assess loss of score resolution. Keep all continuation arms together."""
    at_cap = q >= 1 - 1e-8
    any_cap = at_cap.any(1)
    every_cap = at_cap.all(1)
    return {
        "outcomes": q.size,
        "at_cap": int(at_cap.sum()),
        "matched_streams": len(q),
        "any_cap": int(any_cap.sum()),
        "all_capped": int(every_cap.sum()),
        "distinct": int((np.ptp(q, axis=1) > 1e-7).sum()),
    }


def main():
    torch.set_num_threads(1)
    d = json.loads(train.OUT.read_text())
    if d["inputs"] != train.origin():
        raise ValueError("wrong training inputs")
    ref = read_net(train.START).requires_grad_(False)
    src = [
        Path("g138_pressure.py"),
        Path("g134_target.py"),
        Path("g129_objective.py"),
        Path("g27_graph.py"),
        Path("g134_diagnostics.py"),
        train.OUT,
        train.bank.mark("hold"),
        train.bosses.bank.mark("hold"),
    ]
    output = {"source": {str(p): digest(p) for p in src}}
    for part in ("train", "hold"):
        rows, _ = train.load(part, ref)
        groups = defaultdict(list)
        caps = defaultdict(Counter)
        for t in rows:
            caps[t["hero"] + "/" + t["tag"] + "/" + t["role"]].update(
                saturation(t["quality"])
            )
            if t["role"] != "draft":
                continue
            cards = t["case"][2].eq(17).numpy()
            g = t["case"][3].numpy() @ COEFS["strong"]
            score = measure(t["full"], t["p"], cards, g, d["scale"]["draft"])
            if score:
                group = t["hero"] + "/" + t["tag"]
                groups[group].append((t["opening"], score))
        output[part + "_caps"] = caps
        output[part] = {k: aggregate(v) for k, v in groups.items()}
        for k, r in output[part].items():
            print(part, k, r["menus"], r["stats"]["observed_minus_null"], flush=True)
    Path("results/graph138-pressure.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    main()
