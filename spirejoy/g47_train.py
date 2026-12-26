"""Separate option ranking and acceptance using only paired simulator outcomes."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

from g26_eval import encode
from g44_train import Buffer, weights
from g45_train import bias, inputs, loss
from g46_diagnose import preference
from g46_train import paired
from g47_data import OUT, jobs, lock, path
from v8_collect import digest
from v9_data import decode

EPOCHS = 20


def read_boss(tag):
    folder = OUT / tag
    src, end = folder / "source.json", folder / "complete.json"
    if json.loads(src.read_text()) != lock() or json.loads(end.read_text()) != {
        str(path(t)): digest(path(t)) for t in jobs(tag)
    }:
        raise ValueError("changed collection")
    rows, counts = [], Counter()
    for i, t in enumerate(jobs(tag)):
        meta = json.loads(path(t).read_text())
        f = path(t).with_suffix(".z")
        if meta["digest"] != digest(f):
            raise ValueError("different boss input")
        counts.update({k: meta[k] for k in ("attempted", "cap", "won")})
        counts["roots"] += 1
        counts["eligible"] += int(bool(meta["menus"]))
        for r in decode(Buffer(f)):
            item = meta["menus"].pop(str(r["index"]), None)
            if not item:
                continue
            if r["dtype"] != 1 or item["room"] != "boss" or r["a"] != item["actual"]:
                raise ValueError("different encounter")
            rows.append(
                {
                    **r,
                    **item,
                    "baseline": r["logits"].astype(np.float32),
                    "hero": t[1],
                    "case": i,
                }
            )
        if meta["menus"]:
            raise ValueError("missing boss decision")
    return rows, {**counts, "manifest": digest(end), "collector": digest(src)}


def battle(row, mode):
    v = np.asarray(row["returns"], float)
    if v.shape != (2, row["n_classes"], 6) or not np.isfinite(v).all():
        raise ValueError("partial encounter")
    if mode == "clear":
        return v[:, :, 0]
    if mode != "boss":
        raise ValueError(mode)
    # Total paid damage only from the simulator's observed ledger.
    damage = v[:, :, 2]
    return 0.55 * v[:, :, 0] + 0.20 * v[:, :, 1] + 0.25 * (damage / (100 + damage))


def labels(row, mode):
    if mode in ("boss", "clear"):
        return weights(battle(row, mode)), None
    if mode not in ("rank", "gate"):
        raise ValueError(mode)
    k = row["cls_kind"]
    take, skip = k == 17, k == 18
    if not np.all(take | skip | (k == 19)) or skip.sum() > 1 or not take.any():
        raise ValueError("uncertain draft structure")
    q = preference(row, "new")
    pairs = weights(q) * (take[:, None] & take[None, :])
    # An action with no skip alternative carries no gate supervision.
    bins = np.zeros((len(k), 2))
    if skip.any():
        advantage = (q - q[:, skip]).clip(-0.25, 0.25) / 0.25
        bins[:, 0] = np.maximum(advantage, 0).mean(0)
        bins[:, 1] = np.maximum(-advantage, 0).mean(0)
    return pairs, bins


def arrays(rows, mode):
    width = max(r["n_classes"] for r in rows)
    n = len(rows)
    x = np.zeros((n, width, len(inputs(rows[0], False)[0])), np.float32)
    raw = np.zeros((n, width), np.float32)
    edge = np.zeros_like(raw)
    keep = np.zeros_like(raw, bool)
    pairs = np.zeros((n, width, width), np.float32)
    bins = np.zeros((n, width, 2), np.float32)
    for i, r in enumerate(rows):
        k = r["n_classes"]
        x[i, :k] = inputs(r, False)
        edge[i, :k] = bias(r)
        raw[i, :k] = r["baseline"] - edge[i, :k]
        keep[i, :k] = r["cls_kind"] == 17 if r["dtype"] == 10 else True
        w, b = labels(r, mode)
        pairs[i, :k, :k] = w
        if b is not None:
            bins[i, :k] = b
    return tuple(map(torch.from_numpy, (x, raw, edge, keep, pairs, bins)))


def gate_loss(t, mask, mass):
    cost = mass[:, :, 0] * softplus(-t) + mass[:, :, 1] * softplus(t)
    return (
        ((cost + 0.0025 * t.square()) * mask).sum(1) / mask.sum(1).clamp_min(1)
    ).mean()


def fit(rows, info, mode):
    torch.manual_seed(47109)
    x, raw, g, mask, w, bins = arrays(rows, mode)
    net = nn.Sequential(
        nn.Linear(x.size(2), 48), nn.SiLU(), nn.Linear(48, 1, bias=False)
    )
    nn.init.zeros_(net[-1].weight)
    gamma = nn.Parameter(torch.tensor(1.0), requires_grad=mode == "rank")
    params = [*net.parameters(), gamma]
    opt = torch.optim.Adam(params, lr=0.01, eps=1e-6)
    history = []
    for _ in range(EPOCHS):
        total = 0.0
        for ix in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            d = net(x[ix]).squeeze(-1)
            if mode == "gate":
                cost = gate_loss(d, mask[ix], bins[ix])
            else:
                cost = loss(d, raw[ix] + gamma * g[ix], mask[ix], w[ix], False)
            cost.backward()
            nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            total += cost.item() * len(ix)
        history.append([total / len(x), gamma.item()])
    params = {
        "graph": False,
        "w": net[0].weight.tolist(),
        "b": net[0].bias.tolist(),
        "out": net[-1].weight[0].tolist(),
        "gain": gamma.item(),
    }
    dest = OUT / mode
    dest.mkdir(exist_ok=True)
    model = dest / "model.json"
    model.write_text(encode(params))
    active = bins.sum(2) > 0 if mode == "gate" else w > 0
    files = [
        "g47_train.py",
        "g47_data.py",
        "g46_train.py",
        "g46_diagnose.py",
        "g45_train.py",
        "g45_features.py",
        "g44_train.py",
        "GRAPH47_PLAN.md",
    ]
    summary = {
        "name": mode,
        "source": info,
        "model": digest(model),
        "files": {k: digest(Path(k)) for k in files},
        "params": sum(p.numel() for p in net.parameters()) + int(mode == "rank"),
        "history": history,
        "menus": len(x),
        "active": int(active.flatten(1).any(1).sum()),
        "comparisons": int(active.sum()),
        "options": int(mask.sum()),
    }
    (dest / "training.json").write_text(encode(summary))
    print(
        mode,
        len(x),
        summary["active"],
        summary["comparisons"],
        history[0],
        history[-1],
        flush=True,
    )


def train(mode):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if mode == "draft":
        rows, info = paired("train")
        heads = ("rank", "gate")
    elif mode == "combat":
        rows, info = read_boss("train")
        heads = ("boss", "clear")
    else:
        raise ValueError(mode)
    for head in heads:
        fit(rows, info, head)


if __name__ == "__main__":
    train(sys.argv[1])
