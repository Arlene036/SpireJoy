"""Factorial test of logged search offsets in each combat objective."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g131_train as old
import g132_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import PRIVATE, draft_loss, optimize, unpack
from g130_train import student
from v8_collect import digest

OUT = Path("results/graph132-training.json")
# Include b in the student for (paired outcomes, replay KL) respectively.
MODES = {
    "mixed": (False, False),
    "branch": (True, False),
    "replay": (False, True),
    "aligned": (True, True),
}


def inputs():
    return old.inputs() | {
        str(f): digest(Path(f))
        for f in (old.OUT, "g132_train.py", "g132_play.py", "GRAPH132_PLAN.md")
    }


def objective(net, args, mask, truth, tag, search):
    z = student(net, args, tag, "fused" if search else "direct")
    return draft_loss(z, mask, truth)


def fit(data, extra, steps):
    nets = {k: read_net(old.first.data.PARENT) for k in MODES}
    opts = {k: optimize(net) for k, net in nets.items()}
    order = list(range(len(extra)))
    Random(130100).shuffle(order)
    batches = np.array_split(order, steps * old.first.EPOCHS)
    history = []
    for epoch in range(old.first.EPOCHS):
        ids = old.plan(data, steps, epoch)
        track = {k: Counter() for k in MODES}
        for j in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for tag in old.first.WIDTH:
                parts = {
                    source: [data[source][tag][idx] for idx in ids[source, tag][j]]
                    for source in ("common", "late")
                }
                selected = [(case, y[2]) for case, y in parts["common"]]
                selected.extend((case, y[1]) for case, y in parts["late"])
                cases, labels = zip(*selected, strict=True)
                args, _, mask = unpack(cases)
                truth = pad_sequence(labels, batch_first=True)
                if tag == "combat":
                    replay, teacher, invalid = unpack(
                        [extra[t] for t in batches[epoch * steps + j]]
                    )
                    goal = teacher.masked_fill(invalid, -1e7).softmax(1)
                for k, net in nets.items():
                    branch, auxiliary = MODES[k]
                    loss = objective(net, args, mask, truth, tag, branch)
                    track[k][tag] += float(loss.detach()) / steps
                    if tag == "combat":
                        aux = objective(net, replay, invalid, goal, "combat", auxiliary)
                        track[k]["teacher"] += float(aux.detach()) / steps
                        loss = (loss + aux) * 0.5
                    (0.5 * loss).backward()
            for opt in opts.values():
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
        history.append(track)
        print(epoch + 1, track, flush=True)
    return nets, history


def export(ref, nets):
    # The no-update control differs from the others only in its combat block.
    control = read_net(play.folder(play.ARMS["mixed"]))
    fixed = read_net(old.first.data.PARENT)
    fixed.load_state_dict(
        {
            n: control.state_dict()[n] if n.startswith(PRIVATE["build"]) else v
            for n, v in fixed.state_dict().items()
        }
    )
    out = {}
    for k, net in (nets | {"fixed": fixed}).items():
        changes = Counter()
        for n, v in net.state_dict().items():
            if (
                k == "mixed" or not n.startswith(PRIVATE["combat"])
            ) and not torch.equal(v, control.state_dict()[n]):
                raise ValueError(("unmatched actor", k, n))
            if not torch.equal(v, ref.state_dict()[n]):
                (tag,) = [t for t, tags in PRIVATE.items() if n.startswith(tags)]
                changes[tag] += 1
        if set(changes) != ({"build"} if k == "fixed" else set(PRIVATE)):
            raise ValueError("missing update")
        path = play.folder(play.ARMS[k])
        if k != "mixed":
            checkpoint(net, path)
        out[k] = {
            "changed": changes,
            "weights": identity(path),
            "tensor": digest(path / "scratch.pt"),
        }
    if len({v["tensor"] for v in out.values()}) != len(out):
        raise ValueError("duplicate arm")
    return out


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = inputs()
    anchor = json.loads(old.OUT.read_text())
    if anchor["inputs"] != old.inputs() or tuple(MODES) != play.CELLS:
        raise ValueError("original controls changed")
    ref = read_net(old.first.data.PARENT).requires_grad_(False)
    errors = Counter()
    early = old.first.cache(old.first.data.records("train"), ref, errors)
    late = old.cache(old.bank.records("train"), ref, errors)
    data, stats = old.prepare(early, late)
    if stats != anchor["groups"] or errors != anchor["errors"]:
        raise ValueError("different target data")
    print("paired banks verified", flush=True)
    extra, meta = old.previous.teach(ref)
    if meta != anchor["teacher"]:
        raise ValueError("unequal replay")
    nets, history = fit(data, extra, anchor["steps"] // old.first.EPOCHS)
    if inputs() != start or any(
        x["mixed"] != y["mixed"] for x, y in zip(history, anchor["epochs"], strict=True)
    ):
        raise ValueError("inconsistent reproduction")
    doc = {
        **anchor,
        "inputs": start,
        "artifacts": export(ref, nets),
        "epochs": history,
        "arms": list(MODES),
        "logged_search": {k: list(v) for k, v in MODES.items()},
    }
    if OUT.exists() and json.loads(OUT.read_text()) != doc:
        raise ValueError("drift")
    OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    train()
