"""Estimate deferred and short returns using only complete simulator forks."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g26_eval import encode
from g44_train import Buffer
from g45_train import loss
from g48_data import OUT, jobs, lock, path
from g48_features import option
from v8_collect import digest
from v9_data import decode

FILES = (
    "GRAPH48_PLAN.md",
    "g48_train.py",
    "g48_data.py",
    "g48_features.py",
    "g45_features.py",
    "g45_train.py",
)
SEED = 481211


def read(tag):
    root = OUT / tag
    tasks = jobs(tag)
    if json.loads((root / "source.json").read_text()) != lock() or json.loads(
        (root / "complete.json").read_text()
    ) != {str(path(t)): digest(path(t)) for t in tasks}:
        raise ValueError("invalid fork collection")
    rows = []
    count = Counter()
    for i, t in enumerate(tasks):
        f = path(t)
        meta = json.loads(f.read_text())
        buf = f.with_suffix(".z")
        if digest(buf) != meta["digest"] or meta["group"] != t[3]:
            raise ValueError("wrong collection")
        count.update(roots=1, passed_first=int(meta["acts"] > 0), wins=meta["won"])
        for r in decode(Buffer(buf)):
            if r["dtype"] == 10:
                continue
            entry = meta["menus"].pop(str(r["index"]))
            n = r["n_classes"]
            if r["a"] != entry["actual"] or r["dtype"] != (1, 1, 1, 1, 9, 15)[t[3]]:
                raise ValueError("misaligned decision")
            count.update(roots_with_decision=int(entry["act"] == 1), menus=1, options=n)
            count[f"act{entry['act']}"] += 1
            rows.append({**r, **entry, "case": i, "hero": t[1], "group": t[3]})
        if meta["menus"]:
            raise ValueError("missing labels")
    return rows, {**count, "manifest": digest(root / "complete.json")}


def utility(row, mode):
    v = np.asarray(row["returns"], dtype=float)
    if (
        v.shape != (2, row["n_classes"], 7 if row["dtype"] == 1 else 4)
        or not np.isfinite(v).all()
    ):
        raise ValueError("invalid continuation")
    if mode == "short" and row["dtype"] == 1:
        return (
            0.55 * v[:, :, 4]
            + 0.20 * v[:, :, 5]
            + 0.25 * v[:, :, 6] / (100 + v[:, :, 6])
        )
    if mode == "long":
        return (
            0.5 * (v[:, :, 0] + v[:, :, 1])
            + 0.05 * np.minimum(10, v[:, :, 2])
            + 0.25 * np.minimum(v[:, :, 3], 2)
        )
    raise ValueError(mode)


def comparisons(v):
    # Both policy streams must prefer this action. Cap extreme progress gaps.
    delta = v[:, :, None] - v[:, None, :]
    return (delta > 1e-8).all(0) * np.clip(delta.mean(0) / 0.15, 0.0, 1.0)


def network(width):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 1, bias=False))
    nn.init.zeros_(net[-1].weight)
    return net


def save(net, key, history, source, extra_files=()):
    folder = OUT / key
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / "model.json"
    params = {
        "w": net[0].weight.tolist(),
        "b": net[0].bias.tolist(),
        "out": net[-1].weight[0].tolist(),
        "graph": False,
    }
    f.write_text(encode(params))
    summary = {
        "model": digest(f),
        "history": history,
        "source": source,
        "name": key,
        "parameters": sum(p.numel() for p in net.parameters()),
        "files": {k: digest(Path(k)) for k in (*FILES, *extra_files)},
    }
    (folder / "training.json").write_text(encode(summary))
    print(key, history[0], history[-1], source, flush=True)


def fit(rows, info, key):
    combat = key != "build"
    rows = [r for r in rows if (r["dtype"] == 1) == combat]
    n = len(rows)
    width = max(r["n_classes"] for r in rows)
    x = np.zeros((n, width, option(rows[0]).shape[1]), np.float32)
    z = np.zeros((n, width), np.float32)
    valid = np.zeros((n, width), bool)
    w = np.zeros((n, width, width), np.float32)
    for i, r in enumerate(rows):
        k = r["n_classes"]
        x[i, :k] = option(r)
        z[i, :k] = r["logits"]
        valid[i, :k] = True
        w[i, :k, :k] = comparisons(utility(r, "short" if key == "short" else "long"))
    x, z, valid, w = map(torch.from_numpy, (x, z, valid, w))
    net = network(x.size(2))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, eps=1e-6)
    history = []
    for _ in range(20):
        total = 0.0
        for ix in torch.randperm(n).split(96):
            opt.zero_grad(set_to_none=True)
            d = net(x[ix]).squeeze(-1)
            cost = loss(d, z[ix], valid[ix], w[ix], False)
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += cost.item() * len(ix)
        history.append(total / n)
    save(
        net,
        key,
        history,
        {
            **info,
            "train_menus": n,
            "active": int(w.flatten(1).any(1).sum()),
            "compared": int((w > 0).sum()),
        },
    )


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, info = read("train")
    for key in ("long", "short", "build"):
        fit(rows, info, key)


if __name__ == "__main__":
    main()
