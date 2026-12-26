"""Offline intervention study. Train a public-input correction on a fixed scratch policy."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from g26_eval import encode
from g44_fixed import predict
from g44_train import Buffer, values, weights
from g44_train import load as archived
from g45_data import OUT, START, jobs, lock, path
from g45_features import content, features
from v8_collect import digest
from v9_data import decode

FIGHT = ("tactical", "relative", "clear", "mixed")
DRAFT = ("direct", "blind", "shift")
EPOCHS = 20
WIDTH = 48


def read(tag):
    folder = OUT / tag
    tasks = jobs(tag)
    if json.loads((folder / "source.json").read_text()) != lock() or json.loads(
        (folder / "complete.json").read_text()
    ) != {str(path(t)): digest(path(t)) for t in tasks}:
        raise ValueError("changed collector or partial outcomes")
    rows = []
    totals = Counter()
    for i, j in enumerate(tasks):
        p = path(j)
        meta = json.loads(p.read_text())
        z = p.with_suffix(".z")
        if digest(z) != meta["digest"]:
            raise ValueError("different token row")
        totals.update({k: meta[k] for k in ("attempted", "won", "cap")})
        for r in decode(Buffer(z)):
            entry = meta["menus"].pop(str(r["index"]), None)
            if entry:
                if r["dtype"] != 1 or entry["actual"] != r["a"]:
                    raise ValueError("different action")
                rows.append({**r, **entry, "case": i, "hero": j[1]})
        if meta["menus"]:
            raise ValueError("unmatched outcomes")
    return rows, {
        "roots": len(tasks),
        "manifest": digest(folder / "complete.json"),
        **totals,
    }


def combat(r, arm):
    x = np.asarray(r["returns"], dtype=np.float64)
    if x.shape != (2, r["n_classes"], 6) or not np.isfinite(x).all():
        raise ValueError("partial intervention")
    win, joy = x[..., 0], x[..., 1]
    if arm == "clear":
        return win
    if arm == "mixed":
        return 0.6 * win + 0.4 * joy
    if arm not in ("tactical", "relative"):
        raise ValueError("unknown target")
    effect = np.minimum(1.0, (x[..., 3] + 2 * x[..., 4] + 18 * x[..., 5]) / 60.0)
    return 0.5 * win + 0.18 * joy + 0.32 * effect


def dataset(tag, mode):
    if mode == "turn":
        rows, info = read(tag)
        compare = predict(rows, START[2])
        error = max(
            np.max(abs(z - r["logits"])) for z, r in zip(compare, rows, strict=True)
        )
        if error > 5e-4:
            raise ValueError("actor mismatch")
        info["max_error"] = float(error)
    elif mode == "draft":
        xs, info = archived(tag)
        rows = xs[10]
        compare = predict(rows, START[1])
    else:
        raise ValueError("mode")
    for r, z in zip(rows, compare, strict=True):
        r["baseline"] = z.astype(np.float32)
    return rows, info


def bias(r):
    if r["dtype"] == 10:
        e = np.asarray(r["edge"], np.float32)
        return 1.2 * e[:, 0] + 0.8 * e[:, 4]
    return 0.0


def inputs(r, graph):
    return features(r, r["baseline"] - bias(r), graph=graph)


def arrays(rows, name):
    width = max(r["n_classes"] for r in rows)
    n = len(rows)
    x = np.zeros((n, width, len(inputs(rows[0], True)[0])), np.float32)
    old = np.zeros((n, width), np.float32)
    mask = np.zeros((n, width), bool)
    w = np.zeros((n, width, width), np.float32)
    for i, r in enumerate(rows):
        k = r["n_classes"]
        mask[i, :k] = True
        old[i, :k] = r["baseline"]
        x[i, :k] = inputs(r, name != "blind")
        q = values(r) if name in DRAFT else combat(r, name)
        w[i, :k, :k] = weights(q)
    return tuple(map(torch.from_numpy, (x, old, mask, w)))


def loss(change, old, mask, w, relative):
    n = mask.sum(1)
    d = change.masked_fill(~mask, 0.0)
    d = (d - d.sum(1, keepdim=True) / n[:, None]).masked_fill(~mask, 0.0)
    z = d if relative else d + old
    rank = (w * nn.functional.softplus((z[:, None, :] - z[:, :, None]) / 2)).sum(
        (1, 2)
    ) / (w > 0).sum((1, 2)).clamp_min(1)
    return (rank + 0.0025 * d.square().sum(1) / n).mean()


def fit(name, rows, info, dest):
    torch.manual_seed(45101)
    x, old, mask, w = arrays(rows, name)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1, bias=False)
    )
    nn.init.zeros_(net[-1].weight)
    optim = torch.optim.Adam(net.parameters(), lr=0.01, eps=1e-6)
    history = []
    for _ in range(EPOCHS):
        order = torch.randperm(len(x))
        total = 0.0
        for ix in order.split(128):
            optim.zero_grad(set_to_none=True)
            cost = loss(
                net(x[ix]).squeeze(2),
                old[ix],
                mask[ix],
                w[ix],
                name in ("relative", "shift"),
            )
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optim.step()
            total += cost.item() * len(ix)
        history.append(total / len(x))
    params = {
        "w": net[0].weight.tolist(),
        "b": net[0].bias.tolist(),
        "out": net[2].weight[0].tolist(),
        "graph": name != "blind",
    }
    folder = dest / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.json").write_text(encode(params))
    summary = {
        "name": name,
        "source": info,
        "files": {
            k: digest(Path(k))
            for k in ("g45_train.py", "g45_features.py", "g44_train.py")
        },
        "model": digest(folder / "model.json"),
        "params": sum(p.numel() for p in net.parameters()),
        "menus": len(x),
        "actions": int(mask.sum()),
        "active": int((w.sum((1, 2)) > 0).sum()),
        "pairs": int((w > 0).sum()),
        "loss": history,
        "rooms": Counter(r.get("room", "draft") for r in rows),
    }
    (folder / "training.json").write_text(encode(summary))
    print(name, len(rows), summary["pairs"], history[0], history[-1], flush=True)


def train(tag, mode):
    if tag not in ("pilot", "train"):
        raise ValueError("held-out split")
    dest = OUT if tag == "train" else OUT / "quick"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, info = dataset(tag, mode)
    if mode == "draft":
        dest.mkdir(parents=True, exist_ok=True)
        table = content()
        (dest / "content.json").write_text(
            encode({str(i): v.tolist() for i, v in enumerate(table) if v.any()})
        )
        info["content_hash"] = digest(dest / "content.json")
    for name in DRAFT if mode == "draft" else FIGHT:
        fit(name, rows, info, dest)


if __name__ == "__main__":
    train(*sys.argv[1:])
