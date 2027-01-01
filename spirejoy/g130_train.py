"""Distill paired search and outcomes into the policy *before* search."""

import json
from collections import Counter
from itertools import islice
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g129_train as prior
import g130_play as play
import g130_teacher as teacher
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import PRIVATE, draft_loss, features, logits, optimize, unpack
from v8_collect import digest

OUT = Path("results/graph130-training.json")
MODES = ("fused", *play.TRAINED)


def inputs():
    return prior.locks() | {
        str(f): digest(Path(f))
        for f in (
            "GRAPH130_PLAN.md",
            "g130_play.py",
            "g130_teacher.py",
            "g130_train.py",
            prior.OUT,
            teacher.INDEX,
            play.folder(play.ARMS["fused"]) / "scratch.pt",
        )
    }


def bare(net, args):
    # Drop the offset from the student's input, not the target distribution.
    return logits(net, *args[:-1], torch.zeros_like(args[-1]), True)


def student(net, args, tag, mode):
    if tag == "draft":
        return logits(net, *args, False)
    if mode == "fused":
        return logits(net, *args, True)
    return bare(net, args)


def teach(ref):
    records = []
    errors = Counter()
    stream = teacher.stream()
    while group := tuple(islice(stream, 32)):
        records.extend(features(ref, group, True, errors))
    total = json.loads(teacher.INDEX.read_text())["totals"]
    if len(records) != sum(v["menus"] for v in total.values()) or not records:
        raise ValueError("partial teacher dataset")
    return records, {"counts": total, "errors": errors}


def loss_teacher(net, cases):
    args, old, mask = unpack(cases)
    p = old.masked_fill(mask, -1e7).softmax(1)
    return draft_loss(bare(net, args), mask, p)


def fit(data, extra, steps):
    nets = {k: read_net(prior.data.PARENT) for k in MODES}
    opts = {k: optimize(v) for k, v in nets.items()}
    order = list(range(len(extra)))
    Random(130100).shuffle(order)
    plan = [list(map(int, b)) for b in np.array_split(order, steps * prior.EPOCHS)]
    if not all(plan):
        raise ValueError("empty batch")
    logs = []
    for epoch in range(prior.EPOCHS):
        batches = {
            tag: prior.batches(len(data[tag]), width, steps, 129000 + epoch * 2 + i)
            for i, (tag, width) in enumerate(prior.WIDTH.items())
        }
        track = {k: Counter() for k in MODES}
        for j in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for tag in prior.WIDTH:
                cases, y = zip(*(data[tag][i] for i in batches[tag][j]), strict=True)
                args, _, mask = unpack(cases)
                truth = pad_sequence(y, batch_first=True)
                for k, net in nets.items():
                    index = prior.play.TRAINED.index(
                        "survival" if k == "progress" else "joint"
                    )
                    loss = draft_loss(
                        student(net, args, tag, k), mask, truth[:, :, index]
                    )
                    track[k][tag] += float(loss.detach()) / steps
                    if tag == "combat" and k in ("dense", "progress"):
                        extra_loss = loss_teacher(
                            net, [extra[t] for t in plan[epoch * steps + j]]
                        )
                        track[k]["teacher"] += float(extra_loss.detach()) / steps
                        loss = (loss + extra_loss) * 0.5
                    (0.5 * loss).backward()
            for opt in opts.values():
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
        logs.append(track)
        print(epoch + 1, track, flush=True)
    return nets, logs


def export(ref, nets):
    fused = read_net(play.folder(play.ARMS["fused"]))
    manifest = {}
    for k, net in nets.items():
        counter = Counter()
        for n, v in net.state_dict().items():
            if k == "fused" and not torch.equal(v, fused.state_dict()[n]):
                raise ValueError(("fused mismatch", n))
            if (
                k in ("direct", "dense")
                and not n.startswith(PRIVATE["combat"])
                and not torch.equal(v, fused.state_dict()[n])
            ):
                raise ValueError(("unexpected change outside combat", n))
            if not torch.equal(v, ref.state_dict()[n]):
                (tag,) = [tag for tag, t in PRIVATE.items() if n.startswith(t)]
                counter[tag] += 1
        if set(counter) != set(PRIVATE):
            raise ValueError("missing update")
        dst = play.folder(play.ARMS[k])
        if k != "fused":
            checkpoint(net, dst)
        manifest[k] = {
            "changed": counter,
            "weights": identity(dst),
            "tensor": digest(dst / "scratch.pt"),
        }
    return manifest


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = inputs()
    prev = json.loads(prior.OUT.read_text())
    if prev["inputs"] != prior.locks():
        raise ValueError("old inputs changed")
    ref = read_net(prior.data.PARENT).requires_grad_(False)
    data, stats = prior.prepare(prior.data.records("train"), ref)
    if stats != prev["data"]:
        raise ValueError("fork bank changed")
    print("old data verified", flush=True)
    extra, more = teach(ref)
    print("teacher verified", more, flush=True)
    nets, history = fit(data, extra, prev["steps"] // prior.EPOCHS)
    if inputs() != start:
        raise ValueError("inputs changed")
    doc = {
        "inputs": start,
        "artifacts": export(ref, nets),
        "epochs": history,
        "teacher": more,
        "fork": stats,
        "steps": prev["steps"],
        "reproduction": "fused exact",
    }
    if OUT.exists() and json.loads(OUT.read_text()) != doc:
        raise ValueError("reproduction drift")
    OUT.write_text(encode(doc) + "\n")
    print("all four actors verified", flush=True)


if __name__ == "__main__":
    train()
