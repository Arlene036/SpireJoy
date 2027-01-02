"""Train with an independent draft and a matched play for each reward action."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g135_bank as bank
import g135_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import features, logits, optimize, unpack
from g129_objective import distribution
from g129_train import batches
from g133_train import independent
from g134_target import move, returns
from g134_train import BATCH, EPOCHS, compare, kl, same_build
from v8_collect import digest

OUT = Path("results/graph135-training.json")
START = play.folder(play.ARMS["guard"])
TRAIN = bank.ROOT / "train-index.json"
FIRST = ("first", "focus")
WIDE = ("wide", "focus")


def seal():
    if json.loads((bank.ROOT / "source.json").read_text()) != bank.source():
        raise ValueError("bank source changed")
    stats = defaultdict(Counter)
    hashes = []
    for job in bank.jobs():
        if job[0] == "train":
            p = bank.path(job)
            x = bank.read(p)
            if tuple(x["job"]) != job:
                raise ValueError("opening changed")
            stats[job[1]].update(x["stats"])
            hashes.append(digest(p))
    data = {"source": bank.source(), "counts": stats, "hashes": hashes}
    if TRAIN.exists():
        if json.loads(TRAIN.read_text()) != data:
            raise ValueError("training set changed")
    else:
        TRAIN.write_text(encode(data) + "\n")
    return data


def origin():
    return {
        "actor": play.stamp("guard"),
        "files": {
            str(f): digest(Path(f))
            for f in (
                TRAIN,
                "g135_train.py",
                "g135_bank.py",
                "g134_train.py",
                "g134_target.py",
                "g128_data.py",
                "g128_train.py",
                "g129_objective.py",
                "g129_train.py",
                "g133_train.py",
                "g26_eval.py",
                "g26_train.py",
                "g76_train.py",
                "g74_model.py",
                "g26_model.py",
                "g69_policy.py",
                START / "scratch.pt",
                bank.prior.INDEX,
                "results/graph133-training.json",
            )
        },
    }


def selected(branch, k):
    return branch["menus"][-1 if k in FIRST else 0]


def row_groups(roots):
    for root in roots:
        yield root["draft"]
        for branch in root["branches"]:
            yield from branch["menus"]


def load(part, ref, trial=False):
    if part not in bank.N:
        raise ValueError(part)
    all_jobs = bank.jobs()
    original = json.loads(bank.prior.INDEX.read_text())
    index = dict(zip(bank.prior.jobs(), original["hashes"], strict=True))
    if not trial:
        info = json.loads((TRAIN if part == "train" else bank.INDEX).read_text())
        if info["source"] != bank.source():
            raise ValueError("source drift")
    roots = []
    for i, job in enumerate(all_jobs):
        if job[0] != part or (trial and i >= 16):
            continue
        p = bank.path(job)
        old = bank.prior.path(job)
        if (not trial and digest(p) != info["hashes"][i]) or digest(old) != index[job]:
            raise ValueError("inconsistent record")
        root = bank.read(p)
        if tuple(root["job"]) != job or job[2] in play.TEST:
            raise ValueError("unmatched opening")
        draft = bank.read(old)["menus"]["draft"]
        branches = root["branches"]
        if [x["option"] for x in branches] != list(range(len(draft["values"][0]))):
            raise ValueError("incomplete draft")
        for br in branches:
            if br["menus"]:
                if (
                    not 1 <= len(br["menus"]) <= 2
                    or br["menus"][0]["battle"] != br["menus"][-1]["battle"]
                ):
                    raise ValueError("unpaired fight")
                if bool(br["menus"][-1]["matching"]) != br["reachable"]:
                    raise ValueError("wrong target state")
        root["draft"] = draft
        root["branches"] = [br for br in branches if br["menus"]]
        roots.append(root)
    if len(roots) != (16 if trial else 2 * bank.N[part]):
        raise ValueError("incomplete start set")
    errors = Counter()
    for combat in (False, True):
        flat = []
        for root in roots:
            for row in row_groups([root]):
                if (row is root["draft"]) == combat:
                    continue
                d = thaw(row.pop("row"))
                if (
                    not d["sample"]
                    or row["caps"]
                    or d["dtype"] != (1 if combat else 10)
                    or d["n_classes"] != len(row["values"][0])
                ):
                    raise ValueError("wrong support")
                row.update(
                    q=returns(row.pop("values")),
                    hero=root["job"][1],
                    role="combat" if combat else "draft",
                )
                flat.append((row, d))
        for j in range(0, len(flat), BATCH):
            chunk = flat[j : j + BATCH]
            x = features(ref, [r for _, r in chunk], combat, errors)
            for (t, _), case in zip(chunk, x, strict=True):
                t.update(case=case, p=case[-1].double().softmax(0).numpy())
    return roots, errors


def scales(roots):
    v = defaultdict(list)
    for row in row_groups(roots):
        v[row["hero"] + "/" + row["role"]].append(float(row["q"].mean(0).var()))
    return {k: max(0.02, float(np.sqrt(np.mean(x)))) for k, x in v.items()}


def label(roots, scale):
    for row in row_groups(roots):
        p = row["p"]
        tau = scale[row["hero"] + "/" + row["role"]]
        goal = distribution(row["q"], p, tau)[1]
        limited = move(p, goal)
        row["small"] = torch.tensor(limited, dtype=torch.float32)
        row["wide"] = torch.tensor(
            goal if row["role"] == "combat" else limited, dtype=torch.float32
        )


def examples(roots, k, combat):
    if not combat:
        return [(r["draft"], 1.0) for r in roots]
    return [
        (selected(b, k), 1 / len(r["branches"])) for r in roots for b in r["branches"]
    ]


def objective(roots, k, net, combat, stats):
    rows = examples(roots, k, combat)
    if not rows:
        return
    label = "wide" if k in WIDE else "small"
    args, old, pad = unpack([t["case"] for t, _ in rows])
    truth = pad_sequence([t[label] for t, _ in rows], batch_first=True)
    weights = torch.tensor([w for _, w in rows]) / len(roots)
    scores = logits(net, *args, combat)
    loss = weights @ kl(scores, truth, pad)
    if combat:
        anchor = weights @ kl(
            scores - args[-1][..., 0] / 0.30, independent(old, args[-1], pad), pad
        )
        stats["anchor"] += float(anchor.detach())
        stats["combat"] += float(loss.detach())
        (0.25 * (loss + anchor)).backward()
    else:
        stats["draft"] += float(loss.detach())
        (0.50 * loss).backward()


def fit(ref, roots, epochs):
    if len(roots) % BATCH:
        raise ValueError("incomplete batch")
    nets = {k: deepcopy(ref) for k in play.NEW}
    opts = {k: optimize(net) for k, net in nets.items()}
    history = []
    steps = len(roots) // BATCH
    for epoch in range(epochs):
        stats = {k: Counter() for k in nets}
        for indices in batches(len(roots), BATCH, steps, 135000 + epoch):
            batch = [roots[i] for i in indices]
            for k, model in nets.items():
                opt = opts[k]
                opt.zero_grad(set_to_none=True)
                for combat in (False, True):
                    objective(batch, k, model, combat, stats[k])
                for group in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        group["params"], 0.5, error_if_nonfinite=True
                    )
                opt.step()
        history.append(
            {k: {m: v / steps for m, v in s.items()} for k, s in stats.items()}
        )
        print(epoch + 1, history[-1]["first"], flush=True)
    if not all(same_build(nets["first"], net) for net in nets.values()):
        raise ValueError("draft mismatch")
    return nets, history, steps * epochs


def train(mode):
    if mode not in ("smoke", "fit", "reproduce"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trial = mode == "smoke"
    if not trial:
        index = seal()
        src = origin()
    ref = read_net(START).requires_grad_(False)
    roots, errors = load("train", ref, trial)
    scale = scales(roots)
    label(roots, scale)
    nets, history, steps = fit(ref, roots, 1 if trial else EPOCHS)
    result = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if trial:
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
        saved = read_net(folder)
        if not all(
            torch.equal(v, saved.state_dict()[m]) for m, v in net.state_dict().items()
        ):
            raise ValueError("different tensors")
        result[k] = {
            "changed": delta,
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if trial:
        return
    if (
        len({v["weights"]["combat"] for v in result.values()}) != len(nets)
        or src != origin()
    ):
        raise ValueError("unmatched treatments")
    record = {
        "inputs": src,
        "artifacts": result,
        "steps": steps,
        "batch": BATCH,
        "epochs": history,
        "counts": index["counts"],
        "scale": scale,
        "errors": errors,
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != record:
            raise ValueError("training record drift")
        print("four policies and training record reproduced")
    else:
        OUT.write_text(encode(record) + "\n")


if __name__ == "__main__":
    train(sys.argv[1])
