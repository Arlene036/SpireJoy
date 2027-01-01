"""Two independent private transformer updates, using upstream paired experiments."""

import json
from pathlib import Path
from statistics import fmean

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g117_objective import decode_trial
from g120_train import PARENT, SCOPES, Update
from g122_focus import rewards as contrast
from g122_train import LR, STEPS, TEMP, batches, objective, pack, prepare, rewards
from g123_bank import rows
from g123_collect import ROOT, gather
from g123_entries import BASE, TEST, load
from g123_play import ARMS, NEW, folder
from v8_collect import digest

DRAFT_STEPS = 72
OUT = Path("results/graph123-training.json")


def origin():
    sets = [{r["opening"] for r in load(t)} for t in ("train", "hold")]
    if sets[0] & sets[1] or set(TEST) & (sets[0] | sets[1]):
        raise ValueError("opening leakage")
    init = PARENT / "scratch.pt"
    parent = json.loads(Path("results/graph118-training.json").read_text())["actors"][
        "joint"
    ]
    if digest(init) != parent["tensor"] or identity(PARENT) != parent["weights"]:
        raise ValueError("unverified ancestry")
    return {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("GRAPH123_PLAN.md"),
            Path("g122_focus.py"),
            Path("g122_train.py"),
            Path("g120_train.py"),
            Path("g118_train.py"),
            Path("g117_objective.py"),
            Path("g123_play.py"),
            Path("results/graph118-training.json"),
            ROOT / "complete.json",
            BASE / "train/complete.json",
            init,
        )
    }


def pool():
    stats = {}
    groups = {k: {h: [] for h in HEROES} for k in ("sequence", "combat_only")}
    for t, trials in gather():
        h = t["hero"]
        y = rewards(trials)
        centered = contrast(trials)
        n = sum(r["clear"] for r in trials)
        d = stats.setdefault(
            h,
            {
                "roots": 0,
                "clear": 0,
                "won": 0,
                "mixed": 0,
                "changed": 0,
                "rows": 0,
                "choices2": 0,
                "three": 0,
                "act2": 0,
            },
        )
        d["roots"] += 1
        d["mixed"] += int(0 < n < len(trials))
        d["changed"] += int(max(abs(y - centered)) > 1e-10)
        for key in ("clear", "won", "three", "act2"):
            d[key] += sum(r[key] for r in trials)
        for x, a, b in zip(trials, y, centered, strict=True):
            for r, off in decode_trial(x):
                d["rows"] += 1
                d["choices2"] += int(r["dtype"] == 2)
                for k, v in (("sequence", a), ("combat_only", b)):
                    groups[k][h].append((r, off, float(v), 0.0))
    return groups, stats


def combat(k, g):
    net = read_net(PARENT)
    params = [p for key, p in net.named_parameters() if key.startswith(SCOPES[1])]
    optimizer = torch.optim.Adam(params, lr=LR, eps=1e-6)
    history = []
    for epoch in range(STEPS):
        values = []
        for group in batches(g, epoch):
            b, e, z, m, offset, a, target, _ = pack(group)
            loss, info = objective((net(b, e) + offset) / TEMP, z, m, a, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
            optimizer.step()
            values.append(info)
        loss, clip, kl = map(fmean, zip(*values, strict=True))
        history.append({"steps": len(values), "loss": loss, "clip": clip, "kl": kl})
        print(k, epoch, history[-1], flush=True)
    checkpoint(net, folder(ARMS[k]))
    return history


def draft():
    net = read_net(PARENT)
    data = list(rows("train"))
    update = Update(net, 10, data)
    losses = [update.step(net, s)["kl"] for s in range(DRAFT_STEPS)]
    checkpoint(net, folder(ARMS["build_only"]))
    return {
        "steps": DRAFT_STEPS,
        "max_error": update.err,
        "tau": update.tau,
        "loss": losses,
        "counts": {h: sum(r["hero"] == h for r in data) for h in HEROES},
        "actions": sum(int(r["n_classes"]) for r in data),
    }


def verify():
    models = {k: read_net(folder(ARMS[k])).state_dict() for k in ("parent", *NEW)}
    changes = {}
    for name, p in models["parent"].items():
        b, c, both = (models[k][name] for k in ("build_only", "combat_only", "joint"))
        for k in ("sequence", "combat_only", "build_only"):
            if not torch.equal(p, models[k][name]) and not name.startswith(
                SCOPES[10 if k == "build_only" else 1]
            ):
                raise ValueError("out of scope update")
        if not torch.equal(both, b if name.startswith(SCOPES[10]) else c):
            raise ValueError("block mismatch")
    for k, m in models.items():
        count = sum(not torch.equal(p, m[n]) for n, p in models["parent"].items())
        if k != "parent" and not count:
            raise ValueError("unchanged network")
        changes[k] = {
            "weights": identity(folder(ARMS[k])),
            "n": count,
            "tensor": digest(folder(ARMS[k]) / "scratch.pt"),
        }
    return changes


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before = origin()
    info = draft()
    print("draft", info["counts"], flush=True)
    groups, stats = pool()
    print(stats, flush=True)
    _, err = prepare(groups["sequence"], read_net(PARENT))
    log = {k: combat(k, g) for k, g in groups.items()}
    net = read_net(folder(ARMS["combat_only"]))
    build = read_net(folder(ARMS["build_only"])).state_dict()
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k.startswith(SCOPES[10]):
                p.copy_(build[k])
    checkpoint(net, folder(ARMS["joint"]))
    if before != origin():
        raise ValueError("training drift")
    OUT.write_text(
        encode(
            {
                "source": before,
                "heroes": stats,
                "max_error": err,
                "draft": info,
                "epochs": log,
                "artifacts": verify(),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
