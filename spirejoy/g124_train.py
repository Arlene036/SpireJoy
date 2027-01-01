"""Controlled two-tower updates on identical traces, differing only in terminal return."""

import json
from pathlib import Path
from unittest.mock import patch

import torch

import g123_train as earlier
from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g120_train import SCOPES, Update, per_stream
from g122_train import prepare, rewards
from g123_probe import alternative
from g124_bank import FIELDS, rows
from g124_collect import ROOT, gather
from g124_entries import BASE, TEST, load
from g124_play import ARMS, NEW, folder
from v8_collect import digest

PARENT = folder(ARMS["parent"])
OUT = Path("results/graph124-training.json")
DRAFT_STEPS = 72
PRIVATE = BASE / "reference"
SETTINGS = ("standard", "late")


def origin():
    a, b = ({t["opening"] for t in load(p)} for p in ("train", "hold"))
    if a & b or set(TEST) & (a | b):
        raise ValueError("overlap")
    init = PARENT / "scratch.pt"
    src = Path("results/graph123-training.json")
    parent = json.loads(src.read_text())["artifacts"]["joint"]
    if digest(init) != parent["tensor"] or identity(PARENT) != parent["weights"]:
        raise ValueError("unverified checkpoint")
    return {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("GRAPH124_PLAN.md"),
            Path("joyrm/tail124.py"),
            Path("g123_train.py"),
            Path("g122_train.py"),
            Path("g123_probe.py"),
            Path("g120_train.py"),
            Path("g118_train.py"),
            Path("g117_objective.py"),
            Path("g124_play.py"),
            src,
            ROOT / "complete.json",
            BASE / "train/complete.json",
            init,
        )
    }


def with_return(record, mode):
    if mode not in SETTINGS:
        raise ValueError("unknown objective")
    values = record["results"].copy()
    if mode == "late":
        values[:, :, FIELDS.index("return")] = values[:, :, FIELDS.index("late")]
    return {**record, "results": values}


def targets(net, data, mode):
    update = Update(net, 10, [with_return(r, mode) for r in data])
    for r in update.items:
        r["target"] = alternative(
            r["target"], r["prob"].astype(float), per_stream(r["results"]), update.tau
        )
    return update


def path(mode, scope):
    if scope == "joint":
        return folder(ARMS["joint" if mode == "late" else "standard"])
    if mode == "standard":
        return PRIVATE / scope / "step206"
    return folder(ARMS[scope])


def fit_build(mode):
    net = read_net(PARENT)
    data = list(rows("train"))
    update = targets(net, data, mode)
    losses = [update.step(net, s)["kl"] for s in range(DRAFT_STEPS)]
    checkpoint(net, path(mode, "build_only"))
    return {
        "steps": DRAFT_STEPS,
        "max_error": update.err,
        "tau": update.tau,
        "loss": losses,
        "menus": {h: sum(r["hero"] == h for r in data) for h in HEROES},
        "actions": sum(int(r["n_classes"]) for r in data),
    }


def late_adv(trials):
    if any(abs(t["terminal"] - t["standard"]) > 1e-10 for t in trials):
        raise ValueError("inconsistent reference")
    return rewards([{**t, "terminal": t["late"]} for t in trials])


def pool():
    with patch.multiple(earlier, gather=gather, contrast=late_adv):
        groups, stats = earlier.pool()
    return {"standard": groups["sequence"], "late": groups["combat_only"]}, stats


def fit(mode, group):
    with patch.multiple(
        earlier, PARENT=PARENT, folder=lambda _: path(mode, "combat_only")
    ):
        history = earlier.combat("combat_only", group)
    net = read_net(path(mode, "combat_only"))
    build = read_net(path(mode, "build_only")).state_dict()
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k.startswith(SCOPES[10]):
                p.copy_(build[k])
    checkpoint(net, path(mode, "joint"))
    return history


def verify():
    ref = read_net(PARENT).state_dict()
    result = {}
    for mode in SETTINGS:
        models = {
            k: read_net(path(mode, k)).state_dict()
            for k in ("build_only", "combat_only", "joint")
        }
        for n, tensor in ref.items():
            affected = False
            for k, scope in (("build_only", 10), ("combat_only", 1)):
                if n.startswith(SCOPES[scope]):
                    affected = True
                    if not torch.equal(models["joint"][n], models[k][n]):
                        raise ValueError("composition mismatch")
                elif not torch.equal(models[k][n], tensor):
                    raise ValueError("scope leak")
            if not affected and not torch.equal(tensor, models["joint"][n]):
                raise ValueError("trunk drift")
        result[mode] = {}
        for k, m in models.items():
            count = sum(not torch.equal(p, m[n]) for n, p in ref.items())
            if not count:
                raise ValueError("no update")
            result[mode][k] = {
                "tensor": digest(path(mode, k) / "scratch.pt"),
                "n": count,
                "weights": identity(path(mode, k)),
            }
    if set(NEW) != {"standard", "build_only", "combat_only", "joint"}:
        raise ValueError("unexpected arm")
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    before = origin()
    builds = {k: fit_build(k) for k in SETTINGS}
    print("menus", builds["late"]["menus"], flush=True)
    groups, stats = pool()
    print(stats, flush=True)
    _, err = prepare(groups["standard"], read_net(PARENT))
    logs = {mode: fit(mode, groups[mode]) for mode in SETTINGS}
    if before != origin():
        raise ValueError("training source drift")
    OUT.write_text(
        encode(
            {
                "source": before,
                "heroes": stats,
                "draft": builds,
                "max_error": err,
                "epochs": logs,
                "artifacts": verify(),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
