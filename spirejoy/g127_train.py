"""Paired updates. Change draft credit only, keeping the non-draft losses and sampling fixed."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

import g125_train as fit
import g126_train as base
import g127_bank as bank
from g26_eval import encode
from g26_model import batch
from g76_train import read_net
from g122_train import kl
from g122_train import objective as sampled
from g127_play import NEW, TEST, folder
from g127_return import assign
from v8_collect import digest

OUT = Path("results/graph127-training.json")
PREV = Path("results/graph126-training.json")
PARENT = base.PARENT
MODULES = base.MODULES


def locks():
    prior = base.locks()
    if prior != json.loads(PREV.read_text())["inputs"]:
        raise ValueError("legacy training inputs changed")
    return (
        prior
        | bank.locks()
        | {
            str(p): digest(Path(p))
            for p in (
                PREV,
                bank.MARK,
                "g127_train.py",
                "g127_play.py",
                "g127_return.py",
                "g26_model.py",
            )
        }
    )


def objective(new, old, mask, chosen, adv):
    if adv.ndim == 1:
        return sampled(new, old, mask, chosen, adv)
    if adv.shape != new.shape or not (adv[~mask] == 0).all():
        raise ValueError("unmatched action advantage")
    p = old.masked_fill(~mask, float("-inf")).softmax(1)
    q = new.masked_fill(~mask, float("-inf")).softmax(1)
    # Clipping in probability space also works for underflowed old probabilities.
    bounded = torch.minimum(torch.maximum(q, 0.8 * p), 1.2 * p)
    core = -torch.minimum(q * adv, bounded * adv).sum(1).mean()
    penalty = kl(new, old, mask)
    frac = (p * (bounded != q)).sum(1).mean()
    return core + 0.05 * penalty, (core.item(), frac.item(), penalty.item())


def minibatch(starts, raw, adv):
    by = defaultdict(list)
    for k in starts:
        for rows, (_, joint) in zip(raw[k], adv[k], strict=True):
            for tag, r in rows:
                by[tag].append((r, joint))
    for tag, records in by.items():
        records.sort(key=lambda x: x[0]["n_tok"])
        for i in range(0, len(records), fit.CHUNK):
            rows, v = zip(*records[i : i + fit.CHUNK], strict=True)
            b, e, z, m = batch(rows)
            a = torch.tensor([r["a"] for r in rows], dtype=torch.long)
            if tag == "draft":
                values = torch.zeros(len(rows), 2, z.shape[1])
                for j, r in enumerate(rows):
                    values[j, :, : r["n_classes"]] = torch.tensor(r["menu_adv"].T)
            else:
                values = torch.tensor(v, dtype=torch.float32).unsqueeze(1).expand(-1, 2)
            yield tag, b, e, z, m, a, values, len(records)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = locks()
    prev = json.loads(PREV.read_text())
    ref = read_net(PARENT).requires_grad_(False)
    with (
        patch.multiple(fit, TEST=TEST, SEEDS=[]),
        patch.object(fit.bank, "rows", lambda part: base.bank.rows()),
    ):
        pools, meta = fit.forks(ref)
    raw, adv, stats = base.compile_data()
    if stats != prev["groups"] or meta != prev["forks"]:
        raise ValueError("unmatched controls")
    menu = assign(raw)
    print("credit", encode(menu), flush=True)
    nets = {k: read_net(PARENT) for k in NEW}
    with patch.object(fit, "LR", base.LR):
        opts = {k: fit.optimizer(net) for k, net in nets.items()}
    errors = Counter()
    logs = []
    for epoch in range(base.EPOCHS):
        rng = Random(126000 + epoch)
        order = list(raw)
        rng.shuffle(order)
        for p in pools.values():
            rng.shuffle(p)
        counts = Counter()
        totals = {k: defaultdict(lambda: np.zeros(3)) for k in NEW}
        for i in range(0, len(order), base.WIDTH):
            group = [
                p[(12 * (i // base.WIDTH) + j) % len(p)]
                for p in pools.values()
                for j in range(12)
            ]
            with patch.multiple(fit, minibatch=minibatch, objective=objective):
                fit.step(
                    epoch,
                    order[i : i + base.WIDTH],
                    raw,
                    adv,
                    nets,
                    opts,
                    ref,
                    group,
                    counts,
                    totals,
                    errors,
                )
            if i % (10 * base.WIDTH) == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "step",
                    i // base.WIDTH + 1,
                    counts,
                    errors,
                    flush=True,
                )
        expected = Counter(prev["epochs"][epoch]["rows"])
        expected["draft"] -= sum(z["excluded"] for z in menu.values())
        if expected != counts:
            raise ValueError("wrong action budget")
        logs.append(
            {
                "rows": counts,
                "metrics": {
                    k: {
                        m: (v / (counts[m] if m != "step" else v[-1])).tolist()
                        for m, v in sm.items()
                    }
                    for k, sm in totals.items()
                },
            }
        )
    if start != locks():
        raise ValueError("changed inputs")
    with patch.object(fit, "folder", folder):
        artifacts = {k: fit.save(net, ref, k) for k, net in nets.items()}
    OUT.write_text(
        encode(
            {
                "inputs": start,
                "forks": meta,
                "groups": stats,
                "menus": menu,
                "epochs": logs,
                "lr": base.LR,
                "mix": fit.MIX,
                "steps": base.EPOCHS * ((len(raw) + base.WIDTH - 1) // base.WIDTH),
                "artifacts": artifacts,
                "max_error": errors,
            }
        )
        + "\n"
    )
    print(artifacts)


if __name__ == "__main__":
    main()
