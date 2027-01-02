"""Directional losses on the exact 256-batch schedule, evaluated at fixed weights."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g145_train as fit
from g26_eval import encode
from g141_rank import rank_loss
from v8_collect import digest


def gradients(net, data, key, schedule):
    net.requires_grad_(False)
    params = [
        p.requires_grad_(True)
        for k, p in net.named_parameters()
        if k.startswith(fit.towers.PRIVATE["combat"])
    ]
    totals = Counter()
    vectors = {}
    for batch in schedule:
        group = [data[i] for i in batch["combat"]]
        args, old, pad = fit.unpack([t["case"] for t in group])
        y = pad_sequence([t["targets"]["wide"] for t in group], batch_first=True)
        changed = torch.tensor([t["move"] for t in group])
        z = fit.predict(net, None, *args, True)
        raw = z - args[-1][..., 0] / 0.30
        d = fit.kl(z if key == "parent" else raw, y, pad)
        anchor = fit.independent(old, args[-1], pad)
        losses = {
            "supported": 0.25 * (d * changed).mean(),
            "other": 0.25 * (d * (~changed)).mean(),
            "retain": 0.025 * fit.kl(raw, anchor, pad).mean(),
            "rank": 0.25
            * rank_loss(0.30 * z - args[-1][..., 0], [t["ordered"] for t in group]),
        }
        for k, l in losses.items():
            totals[k] += float(l.detach()) / len(schedule)
            g = torch.autograd.grad(l, params, retain_graph=k != "rank")
            v = torch.cat([x.flatten() for x in g]).double() / len(schedule)
            if not torch.isfinite(v).all():
                raise ValueError("nonfinite gradient")
            vectors[k] = vectors.get(k, 0) + v
    vectors["total"] = sum(vectors.values())
    return {"loss": dict(totals), "grad": alignment(vectors)}


def alignment(vectors):
    base = vectors["supported"]
    d = base.norm().item()
    if d == 0:
        raise ValueError("no fork signal")
    out = {}
    for k, v in vectors.items():
        prod = float(base @ v)
        norm = v.norm().item()
        out[k] = {
            "relative": prod / d**2,
            "norm": norm,
            "cos": prod / (d * norm) if norm > 1e-10 else None,
        }
    return out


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
    schedule = fit.towers.base.plan(rows)
    ids = [i for b in schedule for i in b["combat"]]
    counts = {}
    for k in ("all", "supported", "other"):
        accept = lambda t, k=k: k == "all" or (k == "supported") == t["move"]
        seen = [i for i in ids if accept(rows[i])]
        pop = [t for t in rows if t["role"] == "combat" and accept(t)]
        counts[k] = {
            "total": len(pop),
            "seen": len(set(seen)),
            "exposures": len(seen),
            "target_agrees_teacher": sum(
                int(t["p"].argmax()) == t["targets"]["wide"].argmax().item()
                for t in pop
            ),
            "teacher_agrees_raw": sum(
                int(t["p"].argmax())
                == (t["case"][4] - t["case"][3][:, 0] / 0.30).argmax().item()
                for t in pop
            ),
        }
    print(counts, flush=True)
    result = {}
    for k in fit.KEYS:
        folder = fit.play.folder(fit.play.ARMS[k])
        if digest(folder / "scratch.pt") != meta["artifacts"][k]["tensor"]:
            raise ValueError("bad weights")
        net, _ = fit.towers.model.read(folder)
        for when, m in [("start", ref), ("end", net)]:
            record = gradients(m, rows, k, schedule)
            result[f"{k}/{when}"] = record
            print(k, when, record, flush=True)
    source = [
        fit.OUT,
        "g145_pressure.py",
        "g145_train.py",
        "g141_rank.py",
        "g140_train.py",
        "g134_train.py",
    ]
    Path("results/graph145-pressure.json").write_text(
        encode(
            {
                "source": {str(p): digest(Path(p)) for p in source},
                "counts": counts,
                "groups": result,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
