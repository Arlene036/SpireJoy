"""Paired, stage-stratified two-tower updates on complete legal menus."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

import g134_bank as legacy
import g137_train as bosses
import g138_bank as bank
import g138_model as model
import g138_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import PRIVATE, optimize, unpack
from g133_train import independent
from g134_target import target
from g134_train import TRAIN_INDEX, compare, kl
from g136_train import prepare, scales
from v8_collect import digest

OUT = Path("results/graph138-training.json")
START = play.folder(play.ARMS["guard"])
BATCH = 16


def origin():
    return {
        "actor": play.stamp("guard"),
        "files": {
            str(f): digest(Path(f))
            for f in (
                bank.mark("train"),
                START / "scratch.pt",
                "g138_train.py",
                "g138_play.py",
                "g138_bank.py",
                "g138_model.py",
                "g137_train.py",
                "g134_bank.py",
                TRAIN_INDEX,
                bosses.bank.mark("train"),
                "g136_bank.py",
                "g136_train.py",
                "GRAPH138_PLAN.md",
                "g134_train.py",
                "g134_target.py",
                "g129_objective.py",
                "g128_data.py",
                "g128_train.py",
                "g133_train.py",
                "g26_eval.py",
                "g26_train.py",
                "g26_model.py",
                "g76_train.py",
                "g74_model.py",
                "g69_policy.py",
                "results/graph129-training.json",
            )
        },
    }


def outcomes(values):
    x = np.asarray(values, dtype=np.float64)
    if (
        x.ndim != 3
        or x.shape[0] != 4
        or x.shape[1] < 2
        or x.shape[2] != 9
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1.000001
        or not np.isin(x[:, :, [0, 6]], [0, 1]).all()
    ):
        raise ValueError("incomplete fork")
    clear, win, quality = (x[:, :, i] for i in (0, 6, 8))
    missing = (win == 1) & (x[:, :, 3] == 1) & (quality == 0)
    clear = np.where(missing, 0, clear)
    if not np.allclose(np.where(missing, 0, x[:, :, 3]), 0.5 * clear * (1 + quality)):
        raise ValueError("inconsistent battle")
    q = reward(0.70 * clear + 0.30 * quality, win)
    return {"clear": clear, "quality": quality, "win": win, "single": q, "full": q}


def reward(fight, win):
    return 0.85 * fight + 0.15 * win


def ordinary(h, s, role, m):
    x = thaw(m["row"])
    if (
        m["caps"]
        or not x["sample"]
        or x["dtype"] != {"draft": 10, "combat": 1}[role]
        or x["n_classes"] != len(m["values"][0])
        or m.get("index", x["index"]) != x["index"]
    ):
        raise ValueError("menu mismatch")
    return dict(
        tag="ordinary",
        hero=h,
        opening=s,
        role=role,
        index=x["index"],
        **outcomes(m["values"]),
    ), x


def records(jobs, index, source, bank_module):
    if index["source"] != source:
        raise ValueError("changed source")
    for job, sha in zip(jobs, index["hashes"], strict=True):
        path = bank_module.path(job)
        if digest(path) != sha or job[2] in play.TEST:
            raise ValueError("changed menu")
        rec = bank_module.read(path)
        if tuple(rec["job"]) != job:
            raise ValueError("wrong partition")
        yield job, rec


def load(part, ref, trial=False):
    raw = []
    if part == "train":
        jobs = [j for j in legacy.jobs() if j[0] == "train"]
        for job, rec in records(
            jobs, json.loads(TRAIN_INDEX.read_text()), legacy.source(), legacy
        ):
            raw.extend(ordinary(*job[1:], role, m) for role, m in rec["menus"].items())
            if trial and len(raw) > 70:
                break
    if not trial:
        index = json.loads(bank.mark(part).read_text())
        for job, rec in records(bank.jobs(part), index, bank.source(), bank):
            raw.extend(ordinary(*job[1:], m["role"], m) for m in rec["menus"])
    data, errors = prepare(raw, ref)
    more, err = bosses.load(part, ref)
    for t in more:
        t["full"] = reward(t["full"] if t["tag"] == "a3" else t["single"], t["win"])
        t["single"] = reward(t["single"], t["win"])
    return data + more, errors | err


def label(data, scale):
    for r in data:
        r["targets"] = {
            k: torch.tensor(target(r[k], r["p"], scale[r["role"]]), dtype=torch.float32)
            for k in ("full", "single")
        }


def plan(data):
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, t in enumerate(data):
        pools[t["role"], t["tag"]][t["hero"]][t["opening"]].append(i)
    rng = Random(138007)
    tags = [
        tag
        for tag, count in (("ordinary", 96), ("a1", 40), ("a2", 40), ("a3", 16))
        for _ in range(count)
    ]
    rng.shuffle(tags)
    schedule = []
    for tag in tags:
        batch = {}
        for role in ("draft", "combat"):
            candidates = pools[role, tag]
            if not candidates:
                raise ValueError("missing stage")
            heroes = sorted(candidates)
            batch[role] = []
            for i in range(BATCH):
                by_start = candidates[heroes[i % len(heroes)]]
                batch[role].append(rng.choice(by_start[rng.choice(sorted(by_start))]))
        schedule.append(batch)
    return schedule


def objective(net, link, group, actor, stats):
    combat = group[0]["role"] == "combat"
    args, old, pad = unpack([x["case"] for x in group])
    key = "full" if actor in ("bridge", "joint") else "single"

    def batch(name):
        return pad_sequence([t["targets"][name] for t in group], batch_first=True)

    z = model.predict(net, link, *args, combat)
    main = kl(z, batch(key), pad).mean()
    if combat:
        raw = z - args[-1][..., 0] / 0.30
        keep = kl(raw, independent(old, args[-1], pad), pad).mean()
        stats["combat"] += float(main.detach())
        stats["keep"] += float(keep.detach())
        (0.25 * (main + keep)).backward()
    else:
        stats["draft"] += float(main.detach())
        (0.5 * main).backward()


def fit(ref, data, trial=False):
    schedule = plan(data)
    nets = {k: deepcopy(ref) for k in play.NEW}
    opts = {k: optimize(net) for k, net in nets.items()}
    links = {}
    for k, opt in opts.items():
        param = torch.nn.Parameter(
            torch.zeros(10, 32), requires_grad=k in ("context", "joint")
        )
        links[k] = param
        if param.requires_grad:
            opt.add_param_group({"params": [param], "lr": 0.01})
    history = []
    exposure = Counter()
    for step, ordered in enumerate(schedule):
        if trial and step >= 4:
            break
        if step % 16 == 0:
            stats = {k: Counter() for k in nets}
        for role, ids in ordered.items():
            for j in ids:
                x = data[j]
                exposure[f"{role}/{x['tag']}/{x['hero']}"] += 1
        for k, m in nets.items():
            batch = ordered
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            for role in ("draft", "combat"):
                objective(m, links[k], [data[j] for j in batch[role]], k, stats[k])
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {u: r / 16 for u, r in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["joint"], flush=True)
    for a, b in (("context", "local"), ("joint", "bridge")):
        if not all(
            torch.equal(t, nets[b].state_dict()[n])
            for n, t in nets[a].state_dict().items()
            if n.startswith(PRIVATE["combat"])
        ):
            raise ValueError("graph affected combat optimization")
        if not links[a].count_nonzero() or links[b].count_nonzero():
            raise ValueError("missing treatment")
    return nets, links, history, exposure


def run(mode):
    if mode not in ("fit", "reproduce", "smoke"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin() if mode != "smoke" else {}
    ref = read_net(START).requires_grad_(False)
    data, errors = load("train", ref, mode == "smoke")
    scale = scales(data)
    label(data, scale)
    nets, links, history, exposure = fit(ref, data, mode == "smoke")
    results = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if mode == "smoke":
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        probes = play.PROBES if k == "joint" else {}
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
            model.write(folder, links[k], probes)
        saved, w = model.read(folder)
        if not torch.equal(w, links[k]) or any(
            not torch.equal(model.read(folder, n)[1], w * r) for n, r in probes.items()
        ):
            raise ValueError("changed projection")
        if not all(
            torch.equal(t, saved.state_dict()[n]) for n, t in net.state_dict().items()
        ):
            raise ValueError("different policy")
        results[k] = {
            "changed": delta,
            "input_norm": float(w.norm()),
            "probes": {key: digest(folder / (key + ".json")) for key in probes},
            "weights": identity(folder),
            "tensor": digest(folder / "scratch.pt"),
        }
    if mode == "smoke":
        return
    if src != origin():
        raise ValueError("source drift")
    doc = {
        "inputs": src,
        "scale": scale,
        "errors": errors,
        "steps": len(history) * 16,
        "batch": BATCH,
        "history": history,
        "exposure": exposure,
        "artifacts": results,
    }
    if mode == "reproduce" or OUT.exists():
        if json.loads(OUT.read_text()) != doc:
            raise ValueError("changed training record")
        print("reproduced all four policies and training record")
    else:
        OUT.write_text(encode(doc) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
