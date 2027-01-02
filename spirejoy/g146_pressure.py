"""Directional losses on the exact 256-batch schedule, evaluated at fixed weights."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g146_train as fit
from g26_eval import encode
from g141_rank import rank_loss
from g145_pressure import alignment
from v8_collect import digest


def gradients(net, link, data, key, role, schedule, budget):
    combat = role == "combat"
    net.requires_grad_(False)
    params = [
        p.requires_grad_(True)
        for k, p in net.named_parameters()
        if k.startswith(fit.towers.PRIVATE["combat" if combat else "build"])
    ]
    if not combat:
        params.append(link.requires_grad_(True))
    totals = Counter()
    vectors = {}
    for batch in schedule:
        group = [data[i] for i in batch[role]]
        args, old, pad = fit.unpack([t["case"] for t in group])
        y = pad_sequence([t["targets"]["wide"] for t in group], batch_first=True)
        changed = torch.tensor([t["move"] for t in group])
        e = torch.zeros_like(args[-1]) if combat else args[-1]
        raw = fit.predict(net, link, *args[:-1], e, combat)
        d = fit.kl(raw, y, pad) * (0.25 if combat else 0.50)
        if fit.play.DESIGN[key][1]:
            d = d * fit.factors(group, budget[role]["normalizer"])
        losses = {"supported": (d * changed).mean(), "other": (d * (~changed)).mean()}
        if combat:
            anchor = fit.independent(old, args[-1], pad)
            losses["retain"] = 0.025 * fit.kl(raw, anchor, pad).mean()
            ranked = 0.30 * fit.predict(net, link, *args, True) - args[-1][..., 0]
        else:
            ranked = raw
        losses["rank"] = (0.25 if combat else 0.10) * rank_loss(
            ranked, [t["ordered"] for t in group]
        )
        for k, l in losses.items():
            totals[k] += float(l.detach()) / len(schedule)
            g = torch.autograd.grad(l, params, retain_graph=k != "rank")
            v = torch.cat([x.flatten() for x in g]).double() / len(schedule)
            if not torch.isfinite(v).all():
                raise ValueError("nonfinite gradient")
            vectors[k] = vectors.get(k, 0) + v
    vectors["total"] = sum(vectors.values())
    return {"loss": dict(totals), "grad": alignment(vectors)}


def main():
    torch.set_num_threads(1)
    meta = json.loads(fit.OUT.read_text())
    if meta["inputs"] != fit.origin():
        raise ValueError("inputs")
    ref = fit.towers.read_net(fit.towers.START).requires_grad_(False)
    rows, _ = fit.towers.base.load("train", ref)
    more = fit.parent.additional()
    support = Counter()
    for t in rows:
        a = fit.prior.corrected(t)
        if t["family"] == "draft":
            b = fit.prior.corrected(more[t["hero"], t["opening"], t["tag"], t["index"]])
            blocks = np.stack([a.mean(0), b.mean(0)])
        else:
            blocks = a.reshape(2, 2, -1).mean(1)
        t["blocks"] = blocks
        p = t["p"]
        delta = blocks - blocks[:, p == p.max()].max(1, keepdims=True)
        t["move"] = bool(np.any(delta.min(0) > 0.05 + 1e-12))
        fit.prior.assign(t, more, support)
    fit.towers.base.label(rows, meta["scale"])
    if more or fit.label(rows) != meta["targets"]:
        raise ValueError("targets")
    result = {}
    for k in fit.KEYS:
        schedule = fit.schedule(rows, k)
        budget = fit.budget(rows, schedule)
        if budget != meta["schedules"][k]:
            raise ValueError("schedule drift")
        folder = fit.play.folder(fit.play.ARMS[k])
        if digest(folder / "scratch.pt") != meta["artifacts"][k]["tensor"]:
            raise ValueError("bad weights")
        for role in ("draft", "combat"):
            for when in ("start", "end"):
                net, link = (
                    (ref, torch.zeros(10, 32))
                    if when == "start"
                    else fit.towers.model.read(folder)
                )
                record = gradients(net, link, rows, k, role, schedule, budget)
                result[f"{k}/{role}/{when}"] = record
                print(k, role, when, record["grad"]["total"], flush=True)
    source = [
        fit.OUT,
        "g146_pressure.py",
        "g146_train.py",
        "g145_pressure.py",
        "g141_rank.py",
        "g140_train.py",
        "g134_train.py",
    ]
    Path("results/graph146-pressure.json").write_text(
        encode(
            {
                "source": {str(p): digest(Path(p)) for p in source},
                "counts": meta["schedules"],
                "groups": result,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
