"""Factor the learned graph response and explicit bias on the same held-out menus."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g44_train import load, values, weights
from g45_fixed import infer
from g45_train import OUT, bias, dataset
from v8_collect import digest


def agreement(rows):
    c = Counter()
    for r in rows:
        g = bias(r).astype(float)
        w = weights(values(r))
        delta = g[:, None] - g[None, :]
        keep = (w > 0) & (np.abs(delta) > 1e-6)
        c["menus"] += 1
        c["active"] += int(keep.any())
        c["unanimous"] += int((w > 0).sum())
        c["directional"] += int(keep.sum())
        c["mass"] += float(w[keep].sum())
        oppose = keep & (delta < 0)
        c["oppose"] += int(oppose.sum())
        c["oppose_mass"] += float(w[oppose].sum())
    return dict(c)


def audit(rows):
    # Keep baseline fixed including g so that infer() subtracts exactly the same
    # g from the logit feature. Zero only the last ten columns of the head.
    import torch

    from g45_train import inputs

    m = json.loads((OUT / "direct" / "model.json").read_text())
    assert m["graph"]
    full = infer(rows, "direct")
    blind = np.concatenate([inputs(r, False) for r in rows])
    net = torch.nn.Sequential(
        torch.nn.Linear(65, 48), torch.nn.SiLU(), torch.nn.Linear(48, 1, bias=False)
    )
    with torch.no_grad():
        for p, v in zip(net.parameters(), [m["w"], m["b"], [m["out"]]], strict=True):
            p.copy_(torch.tensor(v))
        change = net(torch.from_numpy(blind)).flatten().numpy()
    parts = np.split(change, np.cumsum([r["n_classes"] for r in rows])[:-1])
    totals = Counter()
    metrics = defaultdict(list)
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("expected one menu per opening")
    for r, z, d in zip(rows, full, parts, strict=True):
        g = bias(r).astype(float)
        a = r["baseline"].astype(float) + d
        without = a - g
        q = values(r).mean(0)
        active = np.ptp(g) > 1e-6
        totals["menus"] += 1
        totals["active"] += int(active)
        for label, old, new in (
            ("explicit", without, a),
            ("learned", a, z),
            ("combined", without, z),
            ("fourfold", z, z + 3 * g),
        ):
            totals[label + "_top"] += int(old.argmax() != new.argmax())
            delta = prob(new) - prob(old)
            metrics[label + "_tv"].append(0.5 * np.abs(delta).sum())
            metrics[label + "_q"].append(delta @ q)
            if active:
                metrics[label + "_alignment"].append(delta @ g)
        if active:
            effect = (prob(z) - prob(a)) @ g
            totals["oppose"] += int(effect < -1e-6)
            totals["reinforce"] += int(effect > 1e-6)
            totals["reverse"] += int((prob(z) - prob(without)) @ g < -1e-6)
        if np.max(np.abs(r["edge"])) < 1e-8 and np.max(np.abs(z - a)) > 1e-4:
            raise ValueError("non-graph features changed")
    return {
        "counts": dict(totals),
        "intervals": {k: interval(v) for k, v in metrics.items()},
    }


if __name__ == "__main__":
    rows, source = dataset("panel", "draft")
    result = {h: audit([r for r in rows if r["hero"] == h]) for h in HEROES}
    for split in ("train", "panel"):
        batch, _ = load(split)
        for h in HEROES:
            result[h][split] = agreement([r for r in batch[10] if r["hero"] == h])
    result["source"] = source
    result["model"] = digest(OUT / "direct" / "model.json")
    Path("results/graph45-graph.json").write_text(encode(result) + "\n")
