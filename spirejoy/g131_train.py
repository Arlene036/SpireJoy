"""Allocate half the paired batches to mature encounters, holding the optimizer fixed."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g129_train as first
import g130_train as previous
import g131_fork as bank
import g131_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import PRIVATE, draft_loss, features, optimize, unpack
from g129_objective import calibrate, targets
from v8_collect import digest

OUT = Path("results/graph131-training.json")
MODES = play.NEW


def inputs():
    return previous.inputs() | {
        str(f): digest(Path(f))
        for f in (
            "g130_train.py",
            previous.OUT,
            "g131_train.py",
            "g131_play.py",
            "g131_open.py",
            "g131_fork.py",
            "GRAPH131_PLAN.md",
            bank.mark("train"),
            bank.src.mark("train"),
        )
    }


def utility(raw):
    v = np.asarray(raw, dtype=np.float64)
    if (
        v.ndim != 4
        or v.shape[:2] != (2, 4)
        or v.shape[-1] != 8
        or v.shape[2] < 2
        or not np.isfinite(v).all()
        or v.min() < 0
        or v.max() > 1.000001
    ):
        raise ValueError("bad paired intervention")
    return v[..., :6].reshape(*v.shape[:3], 2, 3) @ np.array([0.30, 0.40, 0.30])


def select(q, seed):
    # Four independent streams in both arms. One of each policy per target half.
    which = (np.arange(4) + seed) % 2
    return q[0], q[which, np.arange(4)]


def cache(rows, ref, errors):
    table = defaultdict(list)
    for r in rows:
        table[r["hero"] + "/" + r["tag"]].append(r)
    for key, group in table.items():
        for i in range(0, len(group), 32):
            block = group[i : i + 32]
            prepared = features(ref, block, key.endswith("/combat"), errors)
            for r, case in zip(block, prepared, strict=True):
                if np.max(abs(case[-1].softmax(0).numpy() - r["prob"])) >= 5e-5:
                    raise ValueError("changed state probabilities")
                r["case"] = case
                r["q"] = utility(r["values"])
    return table


def tensor(items):
    y = torch.tensor(np.stack(items), dtype=torch.float32)
    if (
        not torch.allclose(y.sum(1), torch.ones(len(items)))
        or not y.isfinite().all()
        or y.min() < 0
    ):
        raise ValueError("invalid distribution")
    return y


def prepare(early, late):
    # Keep each hero's scale separate. Never access validation labels in calibration.
    stats = {}
    data = {
        name: {tag: [] for tag in first.WIDTH} for name in ("common", "early", "late")
    }
    if set(early) != set(late) or len(early) != 4:
        raise ValueError("unpaired groups")
    for key, rows in early.items():
        tag = rows[0]["tag"]
        u = calibrate(r["q"] for r in rows)
        u4 = calibrate(r["q"][:4] for r in rows)
        for r in rows:
            z = targets(r["q"], r["prob"], u)
            sample = tensor([z["joint"]] * 3 + [z["survival"]])
            data["common"][tag].append((r["case"], sample))
            y = targets(r["q"][:4], r["prob"], u4)["joint"]
            data["early"][tag].append((r["case"], tensor([y])))
        mature = late[key]
        scenarios = [select(r["q"], r["opening"]) for r in mature]
        # Fix scale to the single policy, so the comparison only changes who continues.
        scale = calibrate(x[0] for x in scenarios)
        counts = Counter()
        for r, (a, b) in zip(mature, scenarios, strict=True):
            solo = targets(a, r["prob"], scale)["joint"]
            pooled = targets(b, r["prob"], scale)
            y = tensor([solo, pooled["joint"], pooled["survival"]])
            data["late"][tag].append((r["case"], y))
            counts.update(
                menus=1,
                options=len(r["prob"]),
                equivalent=int(np.ptp(b[:, :, 1].mean(0)) < 1e-9),
                changed=int(solo.argmax() != pooled["joint"].argmax()),
                later=int((r["fight"] or 0) > 1),
                elite=int(r["room"] == "elite"),
            )
        stats[key] = {
            "six": u.tolist(),
            "four": u4.tolist(),
            "late": scale.tolist(),
            "counts": counts,
        }
    return data, stats


def plan(data, steps, epoch):
    return {
        (source, tag): first.batches(
            len(by_tag[tag]), width // 2, steps, 131000 + epoch * 10 + 2 * i + t
        )
        for i, (source, by_tag) in enumerate(data.items())
        for t, (tag, width) in enumerate(first.WIDTH.items())
    }


def fit(data, extra, steps):
    nets = {k: read_net(first.data.PARENT) for k in MODES}
    opts = {k: optimize(net) for k, net in nets.items()}
    order = list(range(len(extra)))
    Random(130100).shuffle(order)
    batches = np.array_split(order, steps * first.EPOCHS)
    history = []
    for epoch in range(first.EPOCHS):
        ids = plan(data, steps, epoch)
        track = {k: Counter() for k in MODES}
        for j in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for tag in first.WIDTH:
                parts = {
                    source: [data[source][tag][idx] for idx in ids[source, tag][j]]
                    for source in data
                }
                for m, (k, net) in enumerate(nets.items()):
                    selected = [(case, y[m]) for case, y in parts["common"]]
                    selected.extend(
                        (case, y[max(0, m - 1)])
                        for case, y in parts["early" if k == "early" else "late"]
                    )
                    cases, targets_batch = zip(*selected, strict=True)
                    args, _, mask = unpack(cases)
                    truth = pad_sequence(targets_batch, batch_first=True)
                    loss = draft_loss(
                        previous.student(net, args, tag, "direct"), mask, truth
                    )
                    track[k][tag] += float(loss.detach()) / steps
                    if tag == "combat":
                        aux = previous.loss_teacher(
                            net, [extra[t] for t in batches[epoch * steps + j]]
                        )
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
    manifest = {}
    for k, net in nets.items():
        changes = Counter()
        for n, v in net.state_dict().items():
            if not torch.equal(v, ref.state_dict()[n]):
                (tag,) = [t for t, tags in PRIVATE.items() if n.startswith(tags)]
                changes[tag] += 1
        if set(changes) != set(PRIVATE):
            raise ValueError("missing update")
        path = play.folder(play.ARMS[k])
        checkpoint(net, path)
        manifest[k] = {
            "changed": changes,
            "weights": identity(path),
            "tensor": digest(path / "scratch.pt"),
        }
    if len({x["tensor"] for x in manifest.values()}) != len(nets):
        raise ValueError("duplicated arm")
    return manifest


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = inputs()
    anchor = json.loads(previous.OUT.read_text())
    if anchor["inputs"] != previous.inputs():
        raise ValueError("original controls changed")
    ref = read_net(first.data.PARENT).requires_grad_(False)
    errors = Counter()
    early = first.cache(first.data.records("train"), ref, errors)
    late = cache(bank.records("train"), ref, errors)
    data, stats = prepare(early, late)
    print(stats, flush=True)
    extra, meta = previous.teach(ref)
    if meta != anchor["teacher"]:
        raise ValueError("unequal rehearsal")
    nets, history = fit(data, extra, anchor["steps"] // first.EPOCHS)
    if inputs() != start:
        raise ValueError("bank changed")
    doc = {
        "inputs": start,
        "artifacts": export(ref, nets),
        "epochs": history,
        "steps": anchor["steps"],
        "teacher": meta,
        "errors": errors,
        "groups": stats,
        "arms": list(MODES),
        "opportunities": json.loads(bank.src.mark("train").read_text())["counts"],
        "trials": json.loads(bank.mark("train").read_text())["groups"],
    }
    if OUT.exists() and json.loads(OUT.read_text()) != doc:
        raise ValueError("drift")
    OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    train()
