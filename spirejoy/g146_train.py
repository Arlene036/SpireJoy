"""Compare full menu coverage and reweighting of validated alternatives."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g141_train as towers
import g142_train as parent
import g143_train as prior
import g145_train as control
import g146_play as play
from g26_eval import encode, identity
from g128_train import optimize, unpack
from g133_train import independent
from g134_train import kl
from g138_model import predict
from g145_coverage import allocate
from v8_collect import digest

OUT = Path("results/graph146-training.json")


KEYS = tuple(play.DESIGN)
label = control.label
BOOST = 4.0


def origin():
    if json.loads(control.OUT.read_text())["inputs"] != control.origin():
        raise ValueError("changed baseline")
    return {
        str(p): digest(Path(p))
        for p in (
            control.OUT,
            "g145_train.py",
            "g145_coverage.py",
            "g146_train.py",
            "g146_play.py",
            "GRAPH146_PLAN.md",
            "g141_train.py",
            "g140_train.py",
            "g141_rank.py",
            "g128_train.py",
            "g142_gate.py",
            "g138_model.py",
        )
    }


def mark(blocks, p):
    delta = blocks - blocks[:, p == p.max()].max(1, keepdims=True)
    return delta.min(0) > 0.05 + 1e-12


def budget(rows, schedule):
    result = {}
    for role in ("draft", "combat"):
        ids = [j for b in schedule for j in b[role]]
        n = sum(int(rows[j]["move"]) for j in ids)
        all_ids = [j for j, r in enumerate(rows) if r["role"] == role]
        result[role] = {
            "draws": len(ids),
            "seen": len(set(ids)),
            "total": len(all_ids),
            "eligible": sum(int(rows[j]["move"]) for j in all_ids),
            "seen_eligible": sum(int(rows[j]["move"]) for j in set(ids)),
            "eligible_draws": n,
            "normalizer": 1 + (BOOST - 1) * n / len(ids),
        }
    return result


def factors(group, normalize):
    return torch.tensor([BOOST if t["move"] else 1.0 for t in group]) / normalize


def objective(net, link, group, stats, normalize):
    combat = group[0]["role"] == "combat"
    args, old, pad = unpack([t["case"] for t in group])
    y = pad_sequence([t["targets"]["wide"] for t in group], batch_first=True)
    e = torch.zeros_like(args[-1]) if combat else args[-1]
    scores = predict(net, link, *args[:-1], e, combat)
    main = (kl(scores, y, pad) * factors(group, normalize)).mean()
    if combat:
        keep = kl(scores, independent(old, args[-1], pad), pad).mean()
        stats["combat"] += float(main.detach())
        stats["keep"] += float(keep.detach())
        (0.25 * main + 0.025 * keep).backward()
    else:
        stats["draft"] += float(main.detach())
        (0.5 * main).backward()


def schedule(rows, key):
    base = towers.base.plan(rows)
    return allocate(rows, base) if play.DESIGN[key][0] else base


def fit(ref, data):
    nets = {}
    links = {}
    hist = [{} for _ in range(16)]
    exposure = {}
    budgets = {}
    for key, (cover, weight) in play.DESIGN.items():
        net = nets[key] = deepcopy(ref)
        w = links[key] = torch.nn.Parameter(torch.zeros(10, 32))
        opt = optimize(net)
        opt.add_param_group({"params": [w], "lr": 0.01})
        batches = schedule(data, key)
        b = budgets[key] = budget(data, batches)
        exposure[key] = Counter()
        for name, values in b.items():
            if values["draws"] != 4096 or (cover and values["total"] != values["seen"]):
                raise ValueError((name, values))
        for i, menu in enumerate(batches):
            if i % 16 == 0:
                stats = Counter()
            opt.zero_grad(set_to_none=True)
            for role, ids in menu.items():
                group = [data[j] for j in ids]
                for v in group:
                    exposure[key][f"{v['family']}/{v['tag']}/{v['hero']}"] += 1
                if weight:
                    objective(net, w, group, stats, b[role]["normalizer"])
                else:
                    control.objective(net, w, group, "joint", stats)
                towers.extra(net, w, group, role, stats)
            for g in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    g["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
            if (i + 1) % 16 == 0:
                hist[i // 16][key] = {k: x / 16 for k, x in stats.items()}
                if (i + 1) % 64 == 0:
                    print(key, i + 1, hist[i // 16][key], flush=True)
    return nets, links, hist, exposure, budgets


def main(mode):
    if mode not in ("fit", "reproduce"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    ref = towers.read_net(towers.START).requires_grad_(False)
    rows, err = towers.base.load("train", ref)
    extra = parent.additional()
    if len(rows) != 3044 or len(extra) != 1061:
        raise ValueError("coverage")
    support = Counter()
    for t in rows:
        if t["opening"] in play.TEST:
            raise ValueError("overlap")
        a = prior.corrected(t)
        if t["family"] == "draft":
            b = prior.corrected(extra[(t["hero"], t["opening"], t["tag"], t["index"])])
            t["blocks"] = np.stack([a.mean(0), b.mean(0)])
        else:
            t["blocks"] = a.reshape(2, 2, -1).mean(1)
        t["wins"] = mark(t["blocks"], t["p"])
        t["move"] = bool(t["wins"].any())
        prior.assign(t, extra, support)
    if extra:
        raise ValueError("unused extra outcomes")
    scale = towers.base.scales(rows)
    coverage = towers.base.label(rows, scale)

    baseline = json.loads(control.OUT.read_text())
    if (
        support != baseline["pair_support"]
        or scale != baseline["scale"]
        or coverage != baseline["intervention"]
    ):
        raise ValueError("data drift")
    observations = label(rows)
    print(observations, flush=True)
    nets, links, hist, exposure, budgets = fit(ref, rows)
    if (
        observations != baseline["targets"]
        or len(hist) != 16
        or exposure["parent"] != baseline["exposure"]
        or [v["parent"] for v in hist] != [v["joint"] for v in baseline["history"]]
    ):
        raise ValueError("unmatched training")
    artifacts = {}
    weights = json.loads(parent.OUT.read_text())["models"]["joint"]["parameters"]
    for key in KEYS:
        net, w = nets[key], links[key]
        folder = play.folder(play.ARMS[key])
        if key != "parent" and mode == "fit" and not folder.exists():
            towers.checkpoint(net, folder)
            towers.model.write(folder, w, {})
        towers.check(net, w, folder)
        for k in (
            ("joint", "input", "bare")
            if key == "joint"
            else ([key] if key != "parent" else [])
        ):
            dest = play.material(k)
            if mode == "reproduce" and not dest.exists():
                raise ValueError("missing export")
            parent.gate.export(
                folder / "edges.json",
                dest,
                weights if k == key else None,
                bare=k == "bare",
            )
        artifacts[key] = {
            "changed": towers.compare(ref, net),
            "input_norm": float(w.norm().detach()),
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if (
        artifacts["parent"] != baseline["artifacts"]["joint"]
        or len({t["tensor"] for t in artifacts.values()}) != 4
    ):
        raise ValueError("failed exact parent replication or duplicate fit")
    if budgets["joint"] != budgets["cover"] or budgets["parent"] != budgets["weight"]:
        raise ValueError("confounded schedules")
    if origin() != src:
        raise ValueError("changed dependencies")
    out = {
        "inputs": src,
        "intervention": coverage,
        "scale": scale,
        "errors": err,
        "steps": len(hist) * 16,
        "batch_per_tower": towers.base.BATCH,
        "history": hist,
        "schedules": budgets,
        "boost": BOOST,
        "exposure": exposure,
        "pair_support": support,
        "artifacts": artifacts,
        "targets": observations,
        "actors": {k: play.stamp(k) for k in play.NEW},
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != out:
            raise ValueError("mismatched fit")
        print("matched both towers, graph calibration and training record")
    else:
        OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
