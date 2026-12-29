"""Does the network agree with graph priorities without the inference bias?

Equal-weight graph leaders versus remaining cards. Skip never participates.
Score every checkpoint on identical menus and separate the graph's associations
with two-stream returns from its effect on the sampled policy.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g55_bank import FIELDS
from g65_panel import paired
from g71_signal import matched_returns
from g80_play import BASE, KEYS, home
from v8_collect import digest


def leaders(bias, take):
    take = np.array(take, dtype=bool)
    bias = np.asarray(bias)
    if not np.isfinite(bias).all() or not take.any() or bias.shape != take.shape:
        raise ValueError("wrong graph menu")
    best = take & (bias >= bias[take].max() - 1e-7)
    other = take & ~best
    if not other.any():
        raise ValueError("no graph contrast")
    return best, other


def score(row):
    top, rest = leaders(row["bias"], row["take"])
    y = matched_returns(row)
    d = y[:, top].mean(1) - y[:, rest].mean(1)
    v = dict(zip(FIELDS, d.mean(0).tolist(), strict=True))
    v["engine"] = float(d[:, -3:].mean())
    gap = d[:, 1]
    v.update(both_up=int((gap > 1e-8).all()), both_down=int((gap < -1e-8).all()))
    return v


def mass(top, rest, p):
    t = p[top].sum()
    r = p[rest].sum()
    if not np.isfinite(t + r) or min(t, r) < 0 or t + r <= 0:
        raise ValueError("invalid card mass")
    return float(t / (t + r) - top.sum() / (top.sum() + rest.sum()))


def agreement(values, j):
    """Count within-stream contrasts and directions that reproduce on both."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 3 or v.shape[0] != 2 or v.shape[1] < 2 or v.shape[2] != 6:
        raise ValueError("incomplete pair")
    a, b = np.triu_indices(v.shape[1], 1)
    d = v[:, a, :] - v[:, b, :]
    x, y = d[:, :, 1], d[:, :, j]
    sign = np.where((np.abs(x) > 1e-8) & (np.abs(y) > 1e-8), np.sign(x) * np.sign(y), 0)
    stable = x[0] * x[1] > 0
    return {
        "menus": 1,
        "informative": int(np.any(sign != 0)),
        "opposed": int((sign < 0).sum()),
        "aligned": int((sign > 0).sum()),
        "both_opposed": int((stable & (sign < 0).all(0)).sum()),
        "both_aligned": int((stable & (sign > 0).all(0)).sum()),
        "trials": int(sign.size),
    }


def reward_pairs():
    from g80_play import PRE, STEPS

    path = BASE / "full/train.jsonl"
    batches = list(map(json.loads, path.read_text().splitlines()))
    if len(batches) != STEPS:
        raise ValueError("training incomplete")
    sums = {h: {t: Counter() for t in ("acts", "engine", "local")} for h in HEROES}
    for batch in batches[PRE:]:
        for r in batch["outcomes"]:
            for j, k in ((2, "acts"), (3, "engine"), (5, "local")):
                sums[r["hero"]][k].update(
                    agreement(np.reshape(r["values"], (2, r["options"], 6)), j)
                )
    return {"history": digest(path), "heroes": sums}


def main():
    import torch

    from g80_gate import panel, predict
    from g80_train import SAVES, read_net

    torch.set_num_threads(1)
    source = Path("results/graph80-panel.json")
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(source),
        "heroes": {},
        "sources": {},
    }
    out["training_pairs"] = reward_pairs()
    for h in HEROES:
        data = panel(h)
        masks = [leaders(r["bias"], r["take"]) for r, _ in data]
        points = [score(r) for r, _ in data]
        cohorts = {}
        for arm in KEYS:
            cohorts[arm] = {}
            for step in SAVES:
                root = home(arm) / f"step{step}"
                out["sources"][arm + str(step)] = digest(root / "scratch.pt")
                net = read_net(root)
                net.edges.zero_()
                p = predict(net, data)
                cohorts[arm][step] = np.array(
                    [mass(t, r, v) for (t, r), v in zip(masks, p, strict=True)]
                )
        if any(
            not np.allclose(w[0], cohorts["full"][0], rtol=0, atol=1e-6)
            for w in cohorts.values()
        ):
            raise ValueError("unmatched initialization")
        out["heroes"][h] = {
            "n": len(data),
            "rollouts": {k: paired([z[k] for z in points]) for k in points[0]},
            "alignment": {
                arm: {str(i): paired(v) for i, v in xs.items()}
                for arm, xs in cohorts.items()
            },
            "vs_bare": {
                str(i): paired(cohorts["full"][i] - cohorts["bare"][i]) for i in SAVES
            },
        }
    Path("results/graph80-alignment.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
