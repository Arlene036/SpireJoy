"""Isolate retention pressure from limited label movement, using unchanged self-play."""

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
import g144_play as play
from g26_eval import encode, identity
from g128_train import optimize, unpack
from g133_train import independent
from g134_train import kl
from g138_model import predict
from g144_targets import relax
from v8_collect import digest

OUT = Path("results/graph144-training.json")


KEYS = ("parent", "wide", "weak", "joint")


def origin():
    if json.loads(prior.OUT.read_text())["inputs"] != prior.origin():
        raise ValueError("changed baseline")
    return {
        str(p): digest(Path(p))
        for p in (
            prior.OUT,
            "g144_train.py",
            "g144_targets.py",
            "g144_play.py",
            "GRAPH144_PLAN.md",
            "g141_train.py",
            "g138_train.py",
            "g128_train.py",
            "g133_train.py",
            "g134_train.py",
            "g143_train.py",
        )
    }


def label(data):
    result = {}
    for t in data:
        fam = t["hero"] + "/" + t["family"]
        c = result.setdefault(fam, Counter())
        p = t["p"]
        y = t["targets"]["full"].double().numpy()
        z = relax(p, y, t.pop("blocks"))
        t["targets"]["wide"] = torch.tensor(z, dtype=torch.float32)
        c.update(menus=1, relaxed=int(not np.array_equal(y, z)))
        for key, v in [("old", y), ("new", z)]:
            c[key + "_top"] += int(v.argmax() != p.argmax())
            c[key + "_rare"] += int(p[v.argmax()] < 0.01)
            c[key + "_tv"] += float(0.5 * abs(p - v).sum())
            c[key + "_adv"] += float(t["full"].mean(0) @ (v - p))
    return result


def objective(net, link, group, actor, stats):
    combat = group[0]["role"] == "combat"
    args, old, pad = unpack([x["case"] for x in group])
    key = "wide" if actor in ("wide", "joint") else "full"
    y = pad_sequence([t["targets"][key] for t in group], batch_first=True)
    z = predict(net, link, *args, combat)
    main = kl(z, y, pad).mean()
    if combat:
        raw = z - args[-1][..., 0] / 0.30
        keep = kl(raw, independent(old, args[-1], pad), pad).mean()
        stats["combat"] += float(main.detach())
        stats["keep"] += float(keep.detach())
        weight = 0.025 if actor in ("weak", "joint") else 0.25
        (0.25 * main + weight * keep).backward()
    else:
        stats["draft"] += float(main.detach())
        (0.5 * main).backward()


def fit(ref, data, smoke):
    nets = {k: deepcopy(ref) for k in KEYS}
    links = {k: torch.nn.Parameter(torch.zeros(10, 32)) for k in nets}
    opts = {k: optimize(m) for k, m in nets.items()}
    for k, opt in opts.items():
        opt.add_param_group({"params": [links[k]], "lr": 0.01})
    history = []
    exposure = Counter()
    for step, menu in enumerate(towers.base.plan(data, smoke)):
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
                objective(m, links[k], batch, k, stats[k])
                towers.extra(m, links[k], batch, role, stats[k])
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
        prior.assign(t, extra, support)
    if extra:
        raise ValueError("unused extra outcomes")
    scale = towers.base.scales(rows)
    coverage = towers.base.label(rows, scale)

    baseline = json.loads(prior.OUT.read_text())
    if (
        support != baseline["pair_support"]
        or scale != baseline["scale"]
        or coverage != baseline["intervention"]
    ):
        raise ValueError("data drift")
    observations = label(rows)
    print(observations, flush=True)
    nets, links, hist, exposure = fit(ref, rows, False)
    if (
        len(hist) != 16
        or exposure != baseline["exposure"]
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
    for a, b in (("parent", "weak"), ("wide", "joint")):
        if not torch.equal(links[a], links[b]) or any(
            not torch.equal(x, nets[b].state_dict()[k])
            for k, x in nets[a].state_dict().items()
            if not k.startswith(towers.PRIVATE["combat"])
        ):
            raise ValueError("combat regularizer leaked into build weights")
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
