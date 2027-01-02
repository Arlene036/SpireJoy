"""Add paired ranking over the same long-horizon data and cross private blocks."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch

import g138_model as model
import g138_train as prior
import g140_train as base
import g141_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_train import PRIVATE, optimize, unpack
from g134_train import compare
from g141_rank import WEIGHT, pairs, rank_loss
from v8_collect import digest

OUT = Path("results/graph141-training.json")
START = base.START


def origin():
    prev = json.loads(base.OUT.read_text())
    if prev["inputs"] != base.origin():
        raise ValueError("changed common inputs")
    files = prev["inputs"]["files"].copy()
    for p in [
        base.OUT,
        "GRAPH141_PLAN.md",
        "g141_rank.py",
        "g141_train.py",
        "g141_play.py",
        "g133_train.py",
    ]:
        files[str(p)] = digest(Path(p))
    return {
        "files": files,
        "actor": play.stamp("guard"),
        "control": play.stamp("control"),
    }


def extra(net, link, group, role, stats):
    combat = role == "combat"
    args, _, _ = unpack([x["case"] for x in group])
    z = model.predict(net, link, *args, combat)
    # The search scores do not express a learned preference.
    if combat:
        z = 0.30 * z - args[-1][..., 0]
    rank = rank_loss(z, [x["ordered"] for x in group])
    stats[role + "_ranking"] += float(rank.detach())
    (WEIGHT[role] * rank).backward()


def fit(ref, data, smoke):
    nets = {k: deepcopy(ref) for k in ("control", "joint")}
    links = {k: torch.nn.Parameter(torch.zeros(10, 32)) for k in nets}
    opts = {k: optimize(m) for k, m in nets.items()}
    for k, opt in opts.items():
        opt.add_param_group({"params": [links[k]], "lr": 0.01})
    history = []
    exposure = Counter()
    for step, menu in enumerate(base.plan(data, smoke)):
        if step % 16 == 0:
            stats = {k: Counter() for k in nets}
        for ids in menu.values():
            for j in ids:
                v = data[j]
                exposure[f"{v['family']}/{v['tag']}/{v['hero']}"] += 1
        for k, m in nets.items():
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            for role, ids in menu.items():
                batch = [data[i] for i in ids]
                prior.objective(m, links[k], batch, "joint", stats[k])
                if k == "joint":
                    extra(m, links[k], batch, role, stats[k])
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {a: b / 16 for a, b in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["joint"], flush=True)
    return nets, links, history, exposure


def cross(nets, links):
    baseline = nets["control"].state_dict()
    treatment = nets["joint"].state_dict()
    compare(nets["control"], nets["joint"])
    for role in ("combat", "build"):
        new = deepcopy(nets["control"])
        new.load_state_dict(
            {
                k: treatment[k] if k.startswith(PRIVATE[role]) else v
                for k, v in baseline.items()
            }
        )
        nets[role] = new
        links[role] = links["joint" if role == "build" else "control"]


def check(m, w, folder):
    saved, link = model.read(folder)
    if not torch.equal(w, link) or any(
        not torch.equal(x, saved.state_dict()[k]) for k, x in m.state_dict().items()
    ):
        raise ValueError(f"mismatched actor {folder}")


def run(mode):
    if mode not in ("smoke", "fit", "reproduce"):
        raise ValueError("unknown mode")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    smoke = mode == "smoke"
    inputs = origin()
    ref = read_net(START).requires_grad_(False)
    data, errors = base.load("train", ref, smoke)
    scale = base.scales(data)
    coverage = base.label(data, scale)
    support = Counter()
    for row in data:
        if row["opening"] in play.TEST:
            raise ValueError("overlap")
        ix = pairs(row["full"])
        row["ordered"] = ix
        prefix = row["hero"] + "/" + row["family"]
        support[prefix + "/pairs"] += len(ix)
        support[prefix + "/eligible"] += int(bool(len(ix)))
        support[prefix + "/total"] += 1
    nets, links, history, exposure = fit(ref, data, smoke)
    if smoke:
        print(support, stats_delta(nets))
        return
    old = json.loads(base.OUT.read_text())
    if not (
        coverage == old["intervention"]
        and exposure == old["exposure"]
        and scale == old["scale"]
        and len(history) == 16
        and [x["control"] for x in history] == [x["joint"] for x in old["history"]]
    ):
        raise ValueError("unmatched training")
    delta = stats_delta(nets)
    cross(nets, links)
    artifacts = {}
    for k in play.NEW:
        net = nets[k]
        folder = play.folder(play.ARMS[k])
        if k != "control" and mode == "fit" and not folder.exists():
            checkpoint(net, folder)
            model.write(folder, links[k], {})
        check(net, links[k], folder)
        artifacts[k] = {
            "changed": compare(ref, net),
            "input_norm": float(links[k].norm().detach()),
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if origin() != inputs:
        raise ValueError("source drift")
    doc = {
        "inputs": inputs,
        "intervention": coverage,
        "scale": scale,
        "errors": errors,
        "steps": len(history) * 16,
        "batch_per_tower": base.BATCH,
        "history": history,
        "exposure": exposure,
        "artifacts": artifacts,
        "pair_support": support,
        "delta": delta,
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != doc:
            raise ValueError("changed log")
        print("all four actors reproduced")
    else:
        OUT.write_text(encode(doc) + "\n")


def stats_delta(nets):
    return compare(nets["control"], nets["joint"])


if __name__ == "__main__":
    run(sys.argv[1])
