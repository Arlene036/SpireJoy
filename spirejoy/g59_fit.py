"""Isolated reward-menu readout fit. All targets are from simulator continuations."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g52_train import soft
from g53_audit import infer
from g57_audit import read
from g57_policy import path
from g59_bank import rows
from g59_policy import BASE
from v8_collect import digest


def target(logits, outcomes, paired):
    p = soft(np.asarray(logits, dtype=float))
    advantage = outcomes - (outcomes @ p)[:, None]
    positive = np.maximum(0, advantage.min(0) if paired else advantage[0])
    mass = 0.35 * min(1, positive.max() / 0.12)
    if mass < 1e-9:
        return p, 0.0
    return (1 - mass) * p + mass * (positive**2) / (positive @ positive), mass


def run(k, data):
    net = read("course", 128).requires_grad_(False)
    head = net.base.head_ooc.requires_grad_(True)
    initial = {n: t.clone() for n, t in net.state_dict().items()}
    groups = {}
    weights = []
    subset = []
    for r in data:
        if k == "early" and r["kind"] == "late":
            continue
        y, w = target(r["logits"], r["utility"], k != "single")
        subset.append(r)
        groups.setdefault((r["hero"], r["kind"]), []).append((r, y))
        weights.append(w)
    err = max(
        float(np.abs(a - b["logits"]).max())
        for a, b in zip(infer(net, subset, "base"), subset, strict=True)
    )
    if err > 5e-4 or len(groups) != (2 if k == "early" else 4):
        raise ValueError(("sample drift", err))
    rng = np.random.default_rng(591)
    opt = torch.optim.Adam(head.parameters(), lr=0.0008, eps=1e-6)
    trace = []
    for _ in range(192):
        sample = [
            g[j]
            for g in groups.values()
            for j in rng.integers(len(g), size=32 // len(groups))
        ]
        b, e, _, mask = batch([x[0] for x in sample])
        logits = net(b, e).masked_fill(~mask, -1e7)
        y = torch.zeros_like(logits)
        for i, (_, goal) in enumerate(sample):
            y[i, : len(goal)] = torch.from_numpy(goal)
        loss = torch.nn.functional.kl_div(
            logits.log_softmax(1), y, reduction="batchmean"
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        trace.append(loss.item())
    changed = [n for n, v in net.state_dict().items() if not torch.equal(v, initial[n])]
    if not changed or not all(n.startswith("base.head_ooc.") for n in changed):
        raise ValueError(changed)
    tv = [
        np.abs(soft(z.astype(float)) - soft(r["logits"].astype(float))).sum() / 2
        for z, r in zip(infer(net, subset, "base"), subset, strict=True)
    ]
    home = BASE / k
    home.mkdir(exist_ok=False)
    out = {
        "arm": k,
        "weights": checkpoint(net, home),
        "tensors": digest(home / "scratch.pt"),
        "source": digest(Path(__file__)),
        "prefix": digest(path("course", 128) / "scratch.pt"),
        "panel": digest(BASE / "train/complete.json"),
        "changed": changed,
        "params": sum(p.numel() for p in head.parameters()),
        "updates": len(trace),
        "menus": len(subset),
        "zero": weights.count(0.0),
        "mass": float(np.mean(weights)),
        "error": err,
        "tv": float(np.mean(tv)),
        "first": float(np.mean(trace[:32])),
        "last": float(np.mean(trace[-32:])),
        "counts": {
            h: Counter(str(r["menu_act"]) for r in subset if r["hero"] == h)
            for h in HEROES
        },
    }
    (home / "training.json").write_text(encode(out))
    print(k, out["menus"], out["params"], out["tv"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel = list(rows("train"))
    for name in ("paired", "single", "early"):
        run(name, panel)
