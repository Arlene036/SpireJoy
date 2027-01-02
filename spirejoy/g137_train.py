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

import g137_bank as bank
import g137_play as play
from g26_eval import encode, identity
from g26_train import checkpoint
from g76_train import read_net
from g128_data import thaw
from g128_train import logits, optimize, unpack
from g129_objective import distribution
from g133_train import independent
from g134_target import target
from g134_train import compare, kl, same_build
from g136_train import prepare, scales
from v8_collect import digest

OUT = Path("results/graph137-training.json")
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
                "g137_train.py",
                "g137_play.py",
                "g137_bank.py",
                "g137_open.py",
                "g137_rescue.py",
                "g136_bank.py",
                "g136_train.py",
                "GRAPH137_PLAN.md",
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


def outcomes(scores, tag):
    """At a missing encounter the score is zero, with no bonus for stopping early."""
    x = np.asarray(scores, dtype=np.float64)
    if (
        x.ndim != 3
        or x.shape[0] != 4
        or x.shape[1] < 2
        or x.shape[2] != 7
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1.000001
        or tag not in bank.ORDER
        or not np.isin(x[:, :, [0, 1, 3, 4, 6]], [0, 1]).all()
    ):
        raise ValueError("invalid paired outcomes")
    reached, clear, j1, later, next_clear, j2, win = x.transpose(2, 0, 1)
    if (
        (clear > reached).any()
        or (later > clear).any()
        or (next_clear > later).any()
        or (j1 > reached).any()
        or (j2 > later).any()
        or (win > next_clear).any()
        or (tag == "a3" and not np.array_equal(win, next_clear))
    ):
        raise ValueError("inconsistent paired outcomes")
    single = 0.7 * clear + 0.3 * j1
    second = 0.7 * next_clear + 0.3 * j2
    return {
        "single": single,
        "full": 0.5 * (single + second),
        "second": second,
        "clear": clear,
        "later": later,
        "next_clear": next_clear,
        "quality": j1,
        "later_quality": j2,
        "win": win,
    }


def expand(m, h, s):
    x = thaw(m["row"])
    if (
        not x["sample"]
        or x["dtype"] != {"draft": 10, "combat": 1}[m["role"]]
        or x["n_classes"] != len(m["scores"][0])
        or x["index"] != m["index"]
    ):
        raise ValueError("menu mismatch")
    r = {
        "tag": m["tag"],
        "hero": h,
        "opening": s,
        "index": x["index"],
        "role": m["role"],
        **outcomes(m["scores"], m["tag"]),
    }
    return r, x


def load(part, ref):
    index = json.loads(bank.mark(part).read_text())
    if index["source"] != bank.source(part):
        raise ValueError("collection changed")
    raw = []
    for job, sha in zip(bank.jobs(part), index["hashes"], strict=True):
        path = bank.path(job)
        if (
            digest(path) != sha
            or job[2] not in bank.natural.PARTS[part]
            or job[2] in play.TEST
        ):
            raise ValueError("wrong opening")
        rec = bank.read(path)
        if tuple(rec["job"]) != job:
            raise ValueError("job mismatch")
        raw.extend(expand(m, *job[1:3]) for m in rec["menus"])
    return prepare(raw, ref)


def label(data, scale):
    for r in data:
        goals = {}
        if r["role"] == "combat":
            edge, z = r["case"][-2:]
            r["raw"] = (z.double() - edge[:, 0].double() / 0.30).softmax(0).numpy()
        for key in ("full", "single"):
            tau = scale[r["role"]]
            goals[key] = torch.tensor(target(r[key], r["p"], tau), dtype=torch.float32)
            if r["role"] == "combat":
                supported = distribution(r[key], r["raw"], tau)[1]
                goals[key + "_raw"] = torch.tensor(supported, dtype=torch.float32)
        r["targets"] = goals


def plan(data):
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, t in enumerate(data):
        pools[t["role"], t["tag"]][t["hero"]][t["opening"]].append(i)
    rng = Random(137007)
    tags = [tag for tag in ("a1", "a2", "a3") for _ in range(64)]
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


def objective(net, group, actor, stats):
    combat = group[0]["role"] == "combat"
    args, old, pad = unpack([x["case"] for x in group])
    key = "full" if actor in ("span", "tandem") else "single"

    def batch(name):
        return pad_sequence([t["targets"][name] for t in group], batch_first=True)

    z = logits(net, *args, combat)
    main = kl(z, batch(key), pad).mean()
    if combat:
        raw = z - args[-1][..., 0] / 0.30
        keep = kl(raw, independent(old, args[-1], pad), pad).mean()
        teach = kl(raw, batch(key + "_raw"), pad).mean()
        extra = 0.5 * (keep + teach) if actor in ("rawone", "tandem") else keep
        stats["combat"] += float(main.detach())
        stats["keep"] += float(keep.detach())
        stats["raw_target"] += float(teach.detach())
        (0.25 * (main + extra)).backward()
    else:
        stats["draft"] += float(main.detach())
        (0.5 * main).backward()


def fit(ref, data, trial=False):
    schedule = plan(data)
    nets = {k: deepcopy(ref) for k in play.NEW}
    opts = {k: optimize(net) for k, net in nets.items()}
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
                objective(m, [data[j] for j in batch[role]], k, stats[k])
            for group in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 0.5, error_if_nonfinite=True
                )
            opt.step()
        if (step + 1) % 16 == 0:
            history.append(
                {k: {u: r / 16 for u, r in v.items()} for k, v in stats.items()}
            )
            print(step + 1, history[-1]["tandem"], flush=True)
    if not same_build(nets["tandem"], nets["span"]) or not same_build(
        nets["immediate"], nets["rawone"]
    ):
        raise ValueError("unpaired towers")
    return nets, history, exposure


def run(mode):
    if mode not in ("fit", "reproduce", "smoke"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = origin()
    ref = read_net(START).requires_grad_(False)
    data, errors = load("train", ref)
    scale = scales(data)
    label(data, scale)
    nets, history, exposure = fit(ref, data, mode == "smoke")
    results = {}
    for k, net in nets.items():
        delta = compare(ref, net)
        if mode == "smoke":
            print(k, delta, errors)
            continue
        folder = play.folder(play.ARMS[k])
        if mode == "fit" and not folder.exists():
            checkpoint(net, folder)
        saved = read_net(folder)
        if not all(
            torch.equal(t, saved.state_dict()[n]) for n, t in net.state_dict().items()
        ):
            raise ValueError("different policy")
        results[k] = {
            "changed": delta,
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
