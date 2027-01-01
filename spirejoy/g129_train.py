"""Matched actor updates. The terminal scorer and the graph receive no gradients."""

import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g129_bank as data
import g129_play as play
from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import LR, PRIVATE, draft_loss, features, logits, optimize, unpack
from g129_objective import calibrate, score, targets
from v8_collect import digest

OUT = Path("results/graph129-training.json")
EPOCHS = 4
WIDTH = {"draft": 16, "combat": 8}


def locks():
    return data.source()["files"] | {
        str(f): digest(Path(f))
        for f in (
            data.mark("train"),
            "g129_objective.py",
            "g129_train.py",
            "g129_play.py",
            "g128_train.py",
            "g26_model.py",
            "g26_train.py",
            "g69_policy.py",
            "g74_model.py",
            "g76_train.py",
            "g120_train.py",
            "g56_policy.py",
        )
    }


def cache(rows, ref, errors):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["hero"] + "/" + r["tag"]].append(r)
    for key, items in buckets.items():
        for j in range(0, len(items), 32):
            group = items[j : j + 32]
            cases = features(ref, group, key.endswith("/combat"), errors)
            for r, case in zip(group, cases, strict=True):
                if np.max(abs(case[-1].softmax(0).numpy() - r["prob"])) >= 5e-5:
                    raise ValueError("probability drift")
                r["case"] = case
                r["q"] = score(r["ys"])
    return buckets


def prepare(rows, ref):
    errors = Counter()
    samples = {tag: [] for tag in WIDTH}
    groups = {}
    for key, items in cache(rows, ref, errors).items():
        scales = calibrate(r["q"] for r in items)
        counts = Counter()
        for r in items:
            goal = targets(r["q"], r["prob"], scales)
            values = torch.tensor(
                np.stack([goal[k] for k in play.TRAINED], axis=1), dtype=torch.float32
            )
            if len(values) != r["n_classes"] or not torch.allclose(
                values.sum(0), torch.ones(len(goal))
            ):
                raise ValueError("target support")
            samples[r["tag"]].append((r["case"], values))
            counts.update(
                menus=1,
                options=len(values),
                trials=len(values) * data.REPS,
                victories=int(r["ys"][:, :, 6].sum()),
                act2_menus=int(r["act"] == 2),
                equal_joint=int(np.ptp(r["q"][:, :, 1].mean(0)) < 1e-9),
            )
        groups[key] = {"scales": scales.tolist(), "stats": counts}
    if set(groups) != {h + "/" + tag for h in HEROES for tag in WIDTH}:
        raise ValueError("incomplete design")
    return samples, {"groups": groups, "errors": errors}


def batches(n, width, steps, seed):
    rng = Random(seed)
    order = []
    while len(order) < width * steps:
        cycle = list(range(n))
        rng.shuffle(cycle)
        order.extend(cycle)
    return [order[i * width : (i + 1) * width] for i in range(steps)]


def train(samples, epochs):
    nets = {k: read_net(data.PARENT) for k in play.TRAINED}
    opts = {k: optimize(net) for k, net in nets.items()}
    steps = max(ceil(len(v) / WIDTH[tag]) for tag, v in samples.items())
    logs = []
    for epoch in range(epochs):
        indices = {
            t: batches(len(samples[t]), w, steps, 129000 + 2 * epoch + i)
            for i, (t, w) in enumerate(WIDTH.items())
        }
        sums = {k: Counter() for k in nets}
        for j in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for tag in WIDTH:
                cases, y = zip(*(samples[tag][i] for i in indices[tag][j]), strict=True)
                args, _, mask = unpack(cases)
                truth = pad_sequence(y, batch_first=True)
                for i, (k, net) in enumerate(nets.items()):
                    loss = draft_loss(
                        logits(net, *args, tag == "combat"), mask, truth[:, :, i]
                    )
                    sums[k][tag] += float(loss.detach()) / steps
                    (0.5 * loss).backward()
            for opt in opts.values():
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
        logs.append(sums)
        print(epoch + 1, sums, flush=True)
    return nets, logs, steps * epochs


def export(ref, nets):
    info = {}
    for k, net in nets.items():
        changed = Counter()
        for n, v in net.state_dict().items():
            if not torch.equal(v, ref.state_dict()[n]):
                (tag,) = [k for k, scope in PRIVATE.items() if n.startswith(scope)]
                changed[tag] += 1
        if set(changed) != set(PRIVATE):
            raise ValueError("wrong scope")
        root = play.folder(play.ARMS[k])
        checkpoint(net, root)
        info[k] = {
            "changed": changed,
            "weights": identity(root),
            "tensor": digest(root / "scratch.pt"),
        }
    return info


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = locks()
    ref = read_net(data.PARENT).requires_grad_(False)
    samples, stats = prepare(data.records("train"), ref)
    nets, logs, steps = train(samples, EPOCHS)
    if locks() != start:
        raise ValueError("inputs changed")
    doc = {
        "inputs": start,
        "data": stats,
        "coverage": json.loads(data.mark("train").read_text())["stats"],
        "lr": LR,
        "epochs": logs,
        "width": WIDTH,
        "steps": steps,
        "artifacts": export(ref, nets),
    }
    OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
