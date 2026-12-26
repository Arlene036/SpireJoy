"""Equal-budget first versus mixed positions from self-generated turn plans."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g44_train import Buffer
from g49_train import cycle, delta, groups, losses, read, target
from g50_bank import check, path, stamp, tasks
from g50_train import BASE, EPOCHS, FILES, OLD, OUT, STEPS, N, additions, init
from v8_collect import digest
from v9_data import decode


def eligible(g, rows, rng, limit=12):
    check(g, rows)
    pairs = []
    for i, _, _, moves, _, _ in g["probes50"]:
        root = rows[i]
        if root["dtype"] != 1 or root["n_classes"] < 2:
            continue
        candidates = [
            r
            for r in rows[i + 1 : i + len(moves)]
            if r["dtype"] == 1 and r["n_classes"] > 1
        ]
        if candidates:
            pairs.append((root, candidates[rng.integers(len(candidates))]))
    return [pairs[i] for i in rng.permutation(len(pairs))[:limit]]


def load(tag):
    folder = BASE / tag
    if json.loads((folder / "source.json").read_text()) != stamp():
        raise ValueError("search bank changed")
    hashes = json.loads((folder / "complete.json").read_text())
    by = {h: [] for h in HEROES}
    rng = np.random.default_rng(50141)
    for t in tasks(tag):
        p = path(t)
        data = json.loads(p.read_text())
        z = p.with_suffix(".z")
        if (
            hashes[str(p)] != digest(p)
            or data["digest"] != digest(z)
            or t[1:] != (data["hero"], data["opening"])
        ):
            raise ValueError("invalid trajectory")
        if data["summary"][-1]:
            continue
        rows = list(decode(Buffer(z)))
        g = {
            "end": len(data["tape"]),
            "probes50": data["plans"],
            "bosses": {str(k): {"act": act} for k, act, *_ in data["summary"][2]},
        }
        for a, b in eligible(g, rows, rng):
            for r in (a, b):
                r.update(hero=t[1], case=t[2])
            by[t[1]].append((a, b))
    return [by[h] for h in HEROES]


def fit(name, pairs, stock, info):
    net = init()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.005)
    rng = np.random.default_rng(500056)
    source = groups(stock)
    y = {id(r): torch.tensor(target(r, "assisted"), dtype=torch.float32) for r in stock}
    history = []
    half = N // 2
    count = 0
    for epoch in range(EPOCHS):
        streams = [cycle(g, STEPS * N, rng) for g in source]
        extra = [
            cycle(g, STEPS * half, np.random.default_rng(50520 + epoch)) for g in pairs
        ]
        totals = np.zeros(3)
        for j in range(STEPS):
            opt.zero_grad(set_to_none=True)
            for tower, width in enumerate((half, N)):
                items = [
                    r
                    for rs in streams[2 * tower : 2 * tower + 2]
                    for r in rs[j * N : j * N + width]
                ]
                b, e, _, m = batch(items)
                labels = torch.nn.utils.rnn.pad_sequence(
                    [y[id(r)] for r in items], batch_first=True
                )
                loss = losses(delta(net, b, e), m, labels)
                totals[tower] += loss.item()
                (loss * (0.5 if tower else 0.25)).backward()
            items = []
            for rs in extra:
                for k, pair in enumerate(rs[j * half : (j + 1) * half]):
                    pos = (k + epoch) % 2 if name == "mixed" else 0
                    items.append(pair[pos])
                    count += pos
            b, e, z, m = batch(items)
            a = torch.tensor([r["a"] for r in items], dtype=torch.long)
            pred = (z + delta(net, b, e)).masked_fill(~m, -1.0e7)
            loss = cross_entropy(pred, a)
            totals[2] += loss.item()
            (loss * 0.25).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        history.append((totals / STEPS).tolist())
        print(name, epoch + 1, history[-1], flush=True)
    out = BASE / name
    result = {
        "name": name,
        "history": history,
        "later": count,
        "pairs": list(map(len, pairs)),
        "source": {
            "initial": digest(OLD / "joy/scratch.pt"),
            "manifest": digest(OUT / "complete.json"),
            "stock": info,
            "bank": digest(BASE / "train/complete.json"),
        },
        "weights": checkpoint(net, out),
        "tensor": digest(out / "scratch.pt"),
        "files": {
            k: digest(Path(k)) for k in (*FILES, "GRAPH50_PROBE.md", "g50_suffix.py")
        },
    }
    (out / "training.json").write_text(encode(result))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    stock, info = read("train")
    stock = stock + additions()
    pairs = load("train")
    print("pairs", list(map(len, pairs)), flush=True)
    for part in ("first", "mixed"):
        fit(part, pairs, stock, info)
