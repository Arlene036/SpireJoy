"""Diagnose the first optimization step without modifying any fitted policy.

Evaluate component gradients on the frozen stage-one model using only training
prefixes. The sweep contributions are the actual old-policy-centered PPO terms.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import encode
from g26_model import batch
from g27_train import center
from g65_schedule import tasks
from g67_train import limit
from g68_train import restore
from g69_policy import policy
from g71_collect import collect
from g72_play import BASE, PRE, STEPS
from g72_schedule import RECORD, schedule
from v8_collect import digest


def components(net, rows):
    b, edge, z, valid = batch(rows)
    projected, raw = policy(net, b, edge, "split")
    logits = projected.masked_fill(~valid, -1e7)
    if (logits.detach() - z).abs().max() > 5e-4:
        raise ValueError("logits do not match")
    logp = F.log_softmax(z, 1)
    old = logp.exp()
    ratio = (F.log_softmax(logits, 1) - logp).exp()
    q = torch.zeros_like(z)
    for i, r in enumerate(rows):
        t = r["branches"]
        q[i, : len(t)] = torch.tensor([(g["joy"] + g["won"]) / 2 for g in t])
    pg = -(old * center(q, old) * ratio).sum(1).mean()
    reg = 0.01 * limit(raw, valid, 2.0).mean()
    skip = (F.softmax(logits, 1) * (b.cls_kind == 18)).sum(1).mean()
    params = [p for p in net.parameters() if p.requires_grad]

    def grad(value):
        parts = torch.autograd.grad(value, params, allow_unused=True, retain_graph=True)
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(params, parts, strict=True)
            ]
        )

    return grad(pg), grad(reg), grad(skip), float(skip.detach())


def stats(net, rows):
    pg, reg, skip, p = components(net, rows)

    def cos(a, b):
        return float(F.cosine_similarity(a, b, dim=0))

    return {
        "menus": len(rows),
        "policy_norm": float(pg.norm()),
        "spread_norm": float(reg.norm()),
        "spread_over_policy": float(reg.norm() / pg.norm()) if pg.norm() else None,
        "alignment": cos(pg, reg),
        "skip_mass": p,
        "policy_to_skip": cos(-pg, skip),
        "spread_to_skip": cos(-reg, skip),
        "sum_to_skip": cos(-pg - reg, skip),
    }


def run(n):
    net, _, _ = restore("full")
    root = BASE / "full" / "step64"
    plan = schedule()
    rows = []
    output = {
        "source": digest(Path(__file__)),
        "plan": digest(RECORD),
        "actor": digest(root / "scratch.pt"),
        "batches": {},
    }
    first = json.loads((BASE / "full" / "train.jsonl").open().readline())
    with ThreadPoolExecutor(n) as pool:
        for i in range(PRE, STEPS, 4):
            jobs = [
                (*t[:3], t[3] + 7100000, *t[4:-2], "split", t[-1])
                for t in tasks("full", root, plan, i)
                if t[5] == "10"
            ]
            records = list(pool.map(collect, jobs))
            if (
                i == PRE
                and [m["outcomes"] for m, _ in records if "outcomes" in m]
                != first["outcomes"]
            ):
                raise ValueError("initial fork mismatch")
            block = [r for _, arr in records for r in arr if "branches" in r]
            if not block or any(r["dtype"] != 10 for r in block):
                raise ValueError("invalid draft")
            rows.extend(block)
            output["batches"][str(i + 1)] = stats(net, block)
    output["pooled"] = stats(net, rows)
    print(output["pooled"])
    Path("results/graph72-gradient.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
