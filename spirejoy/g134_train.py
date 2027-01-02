"""Train two private towers with and without counterfactual follow-up credit."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g134_bank as bank
import g134_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import PRIVATE, features, logits, optimize, unpack
from g129_train import batches
from g133_train import independent
from g134_target import CAP, backup, returns, target
from v8_collect import digest

OUT = Path("results/graph134-training.json")
START = play.folder(play.ARMS["guard"])
TRAIN_INDEX = bank.ROOT / "train-index.json"
BATCH = 16
EPOCHS = 6


def seal():
    """Lock the training subset independently of any validation results."""
    src = json.loads((bank.ROOT / "source.json").read_text())
    if src != bank.source():
        raise ValueError("collection drift")
    jobs = [job for job in bank.jobs() if job[0] == "train"]
    if bank.jobs()[: len(jobs)] != jobs:
        raise ValueError("partition changed")
    counts = defaultdict(Counter)
    hashes = []
    for job in jobs:
        p = bank.path(job)
        d = bank.read(p)
        if tuple(d["job"]) != job:
            raise ValueError("wrong assignment")
        counts["/".join(job[:2])].update(d["stats"])
        hashes.append(digest(p))
    data = {"source": src, "counts": counts, "hashes": hashes}
    if TRAIN_INDEX.exists():
        if json.loads(TRAIN_INDEX.read_text()) != data:
            raise ValueError("changed training subset")
    else:
        TRAIN_INDEX.write_text(encode(data) + "\n")
    return data


def origin():
    return {
        "actor": play.stamp("guard"),
        "files": {
            str(k): digest(Path(k))
            for k in (
                TRAIN_INDEX,
                START / "scratch.pt",
                "g134_train.py",
                "g134_target.py",
                "g134_bank.py",
                "g128_data.py",
                "g128_train.py",
                "g129_train.py",
                "g129_objective.py",
                "g133_train.py",
                "g26_model.py",
                "g26_train.py",
                "g76_train.py",
                "g69_policy.py",
                "g74_model.py",
                "results/graph133-training.json",
            )
        },
    }


def load(part, ref, trial=False):
    """Only expose rows from the selected split to the caller."""
    if part not in bank.PARTS:
        raise ValueError("unknown partition")
    if not trial:
        meta = json.loads((TRAIN_INDEX if part == "train" else bank.INDEX).read_text())
        if meta["source"] != bank.source() or len(meta["hashes"]) != sum(
            1 for j in bank.jobs() if part == "hold" or j[0] == "train"
        ):
            raise ValueError("wrong collection")
    out = defaultdict(list)
    flat = defaultdict(list)
    for i, job in enumerate(bank.jobs()):
        if job[0] != part:
            continue
        path = bank.path(job)
        if trial:
            if i >= 32:
                continue
        elif digest(path) != meta["hashes"][i]:
            raise ValueError("changed menu")
        d = bank.read(path)
        if tuple(d["job"]) != job or job[2] in play.TEST:
            raise ValueError("invalid split")
        for tag, menu in d["menus"].items():
            out[tag].append(menu)
            menu["children"] = {int(a): v for a, v in menu["children"].items()}
            for kind, t in [
                (tag, menu),
                *(("child", ch) for ch in menu["children"].values()),
            ]:
                x = thaw(t.pop("row"))
                t.update(hero=job[1], opening=job[2], tag=kind)
                if (
                    t["caps"]
                    or x["dtype"] != {"combat": 1, "draft": 10, "child": 2}[kind]
                    or x["n_classes"] != len(t["values"][0])
                    or not x["sample"]
                ):
                    raise ValueError("wrong decision")
                vals = t.pop("values")
                t["q"] = returns(vals)
                t["pulse"] = returns(vals, True)
                flat[kind].append((t, x))
    errors = Counter()
    for k, group in flat.items():
        for i in range(0, len(group), BATCH):
            sample = group[i : i + BATCH]
            result = features(ref, [r for _, r in sample], k != "draft", errors)
            for (t, r), c in zip(sample, result, strict=True):
                p = c[-1].double().softmax(0).numpy()
                t.update(case=c, p=p)
    return dict(out), errors


def walk(data):
    for group in data.values():
        for row in group:
            yield row
            yield from row["children"].values()


def group_key(row, signal):
    return "/".join((row["hero"], row["tag"], signal))


def scales(data):
    """Use only the training partition to estimate the action contrast scale."""
    groups = defaultdict(list)
    for t in walk(data):
        for signal in ("q", "pulse"):
            groups[group_key(t, signal)].append(t[signal].mean(0).var())
    return {k: max(0.02, float(np.sqrt(np.mean(v)))) for k, v in groups.items()}


def make_target(k, t, scale):
    signal = "pulse" if k == "pulse" else "q"
    v = t[signal].copy()
    for a, child in t.get("children", {}).items():
        v[:, a] = backup(
            child[signal],
            child["p"],
            scale[group_key(child, signal)],
            k in ("chain", "pulse"),
        )
    return target(v, t["p"], scale[group_key(t, signal)])


def label(data, scale):
    for t in walk(data):
        t["labels"] = {
            k: torch.tensor(make_target(k, t, scale), dtype=torch.float32)
            for k in play.NEW
        }
        if not torch.equal(t["labels"]["solo"], t["labels"]["split"]):
            raise ValueError("split must have the same parent target as solo")


def weights(row, k):
    """One vote per opening. Children split half the combat supervision."""
    n = len(row.get("children", {}))
    if not n:
        return [(1.0, 1.0)]
    if k == "solo":
        return [(1.0, 0.5)] + [(0.0, 0.5 / n)] * n
    return [(0.5, 0.5)] + [(0.5 / n, 0.5 / n)] * n


def kl(scores, goal, pad):
    logp = scores.masked_fill(pad, -1e7).log_softmax(1)
    return (torch.xlogy(goal, goal) - goal * logp).sum(1)


def train_batch(group, combat, nets, stats):
    flat = [x for row in group for x in [row, *row["children"].values()]]
    args, old, pad = unpack([x["case"] for x in flat])
    raw = independent(old, args[-1], pad) if combat else None
    for k, net in nets.items():
        truth = pad_sequence([x["labels"][k] for x in flat], batch_first=True)
        z = logits(net, *args, combat)
        supervised = kl(z, truth, pad)
        if combat:
            fw, rw = torch.tensor([w for r in group for w in weights(r, k)]).T
            fork = (fw @ supervised) / len(group)
            bare = z - args[-1][..., 0] / 0.3
            anchor = (rw @ kl(bare, raw, pad)) / len(group)
            stats[k]["anchor"] += float(anchor.detach())
            stats[k]["combat"] += float(fork.detach())
            loss = 0.25 * (fork + anchor)
        else:
            loss = 0.5 * supervised.mean()
            stats[k]["draft"] += 2 * float(loss.detach())
        loss.backward()


def fit(ref, data, epochs=EPOCHS):
    nets = {k: deepcopy(ref) for k in play.NEW}
    opts = {k: optimize(net) for k, net in nets.items()}
    steps = ceil(max(map(len, data.values())) / BATCH)
    history = []
    for epoch in range(epochs):
        order = {
            key: batches(len(data[key]), BATCH, steps, 134000 + 2 * epoch + i)
            for i, key in enumerate(("draft", "combat"))
        }
        stats = {k: Counter() for k in nets}
        for i in range(steps):
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
            for key in ("draft", "combat"):
                train_batch(
                    [data[key][j] for j in order[key][i]], key == "combat", nets, stats
                )
            for opt in opts.values():
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
        history.append(
            {k: {m: v / steps for m, v in items.items()} for k, items in stats.items()}
        )
        print(epoch + 1, history[-1]["chain"], flush=True)
    return nets, history, steps * epochs


def compare(ref, net):
    changes = Counter()
    for name, value in ref.state_dict().items():
        if not torch.equal(net.state_dict()[name], value):
            (role,) = [k for k, keys in PRIVATE.items() if name.startswith(keys)]
            changes[role] += 1
    if set(changes) != set(PRIVATE):
        raise ValueError("missing tower")
    return changes


def same_build(left, right):
    # The build export also carries an unused combat head. Check every
    # shared and build tensor directly, excluding only the private combat path.
    a, b = left.state_dict(), right.state_dict()
    return a.keys() == b.keys() and all(
        torch.equal(value, b[key])
        for key, value in a.items()
        if not key.startswith(PRIVATE["combat"])
    )


def train(mode):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trial = mode == "smoke"
    if mode not in ("smoke", "fit", "reproduce"):
        raise ValueError(mode)
    if not trial:
        seal()
    original = None if trial else origin()
    ref = read_net(START).requires_grad_(False)
    data, errors = load("train", ref, trial)
    scale = scales(data)
    label(data, scale)
    nets, history, steps = fit(ref, data, 1 if trial else EPOCHS)
    artifacts = {}
    for k, net in nets.items():
        profile = compare(ref, net)
        if trial:
            print(k, profile, errors)
            continue
        folder = play.folder(play.ARMS[k])
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
        saved = read_net(folder)
        if any(
            not torch.equal(t, saved.state_dict()[name])
            for name, t in net.state_dict().items()
        ):
            raise ValueError("changed weights")
        artifacts[k] = {
            "changed": profile,
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if trial:
        return
    if (
        not all(same_build(nets["solo"], nets[k]) for k in ("split", "chain"))
        or len({v["weights"]["combat"] for v in artifacts.values()}) != len(nets)
        or origin() != original
    ):
        raise ValueError("unmatched experiment")
    doc = {
        "inputs": original,
        "artifacts": artifacts,
        "epochs": history,
        "steps": steps,
        "scale": scale,
        "counts": json.loads(TRAIN_INDEX.read_text())["counts"],
        "batch": BATCH,
        "errors": errors,
        "budget": CAP,
    }
    if OUT.exists() or mode == "reproduce":
        if json.loads(OUT.read_text()) != doc:
            raise ValueError("training drift")
        print("all four models and logs reproduced")
    else:
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    train(sys.argv[1])
