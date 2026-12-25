"""Matched updates on eight streams per legal action. Direct comparison of reward readouts."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_fit import RATES, actor_files, explore, rank, safe, step
from g15_model import predict, prepare, project
from g17_towers import group
from g19_fit import slope, update
from g21_collect import BASE, ROLES, ROOT, TRAIN, digest, lock_actor, write
from g21_collect import OUT as PREV
from g21_fit import readstate
from g22_batches import data
from g22_data import RESULT, SAMPLES
from g22_data import validate as check_data
from g22_reward import ARMS, SCORES, calibrate
from g22_sample import OUT

STEPS = 8
MODELS = {k: "g22_" + k for k in ARMS}


def agreement(d):
    """Shrink differences by the squared mean over squared mean plus variance of mean."""
    x = np.asarray(d, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("missing repeats")
    v = x.mean(0) ** 2
    total = v + x.var(axis=0, ddof=1) / len(x)
    return np.divide(v, total, out=np.zeros_like(v), where=total > 0)


def metadata(name):
    folder = ROOT / MODELS[name]
    return {
        "arm": name,
        "inputs": {
            "parent": lock_actor(BASE),
            "receipt": digest(RESULT),
            "train": digest(SAMPLES / "train.json"),
            "calibration": digest(SCORES),
            "rates": RATES,
            "steps": STEPS,
        },
        "actors": [digest(p) for p in actor_files(folder)],
        "state": digest(folder / "joint.pt"),
        "config": digest(folder / "relation.json"),
        "code": {
            k: digest(Path(k + ".py"))
            for k in (
                "g22_fit",
                "g22_batches",
                "g22_reward",
                "g22_data",
                "g22_sample",
                "g21_batches",
                "g21_fit",
                "g19_fit",
                "g15_fit",
                "g15_model",
                "kg_fit",
                "loom_net",
                "g8_data",
                "g17_data",
            )
        },
    }


def validate(name):
    folder = ROOT / MODELS[name]
    info = metadata(name)
    if (
        info != json.loads((folder / "summary.json").read_text())
        or info != json.loads(Path(f"results/graph22-{name}.json").read_text())["meta"]
        or info["config"] != digest(ROOT / BASE / "relation.json")
    ):
        raise ValueError("invalid model receipt")
    return json.loads((folder / "relation.json").read_text())


def save(name, net, state, details):
    import torch

    folder = ROOT / MODELS[name]
    folder.mkdir(exist_ok=True, parents=True)
    changes = Counter(
        group(k)
        for k, x in net.state_dict().items()
        if not torch.equal(state["model"][k], x)
    )
    if set(changes) != {"build", "combat"}:
        raise ValueError(("incorrect towers", changes))
    for i, f in enumerate(actor_files(folder)):
        net.export(f, i == 1, MODELS[name], draft=i == 2)
    torch.save({**state, "model": net.state_dict()}, folder / "joint.pt")
    write(
        folder / "relation.json",
        json.loads((ROOT / BASE / "relation.json").read_text()),
    )
    info = metadata(name)
    write(
        Path(f"results/graph22-{name}.json"),
        {"meta": info, "changes": changes, **details},
    )
    write(folder / "summary.json", info)


def ranks(net, natural, route, streams, col):
    import torch

    from loom_net import forward

    fork = [b for b in natural if not b["route"]]
    totals = np.zeros(3)
    informative = 0
    with torch.no_grad():
        for b in fork:
            raw = forward(net, b)[0]
            b["initial"] = raw
            b["full_initial"] = predict(net, route(b), raw)
            if b["pref"] is None:
                continue
            p = explore(raw, b).exp()
            w = b["pref"] * (
                0.5
                + 0.25
                * (p[:, :, None] + p[:, None, :])
                * b["legal"].sum(1)[:, None, None]
            )
            for j, key in enumerate(b["ids"]):
                if key not in streams:
                    if w[j].any():
                        raise ValueError("unpaired")
                    continue
                curve = streams[key]
                y = curve[:, :, col]
                n = y.shape[1]
                gap = y[:, :, None] - y[:, None, :]
                if not np.array_equal(
                    w[j, :n, :n].numpy() > 0, y.mean(0)[:, None] > y.mean(0)[None, :]
                ):
                    raise ValueError("different contrasts")
                w[j, :n, :n] *= torch.as_tensor(agreement(gap), dtype=w.dtype)
                informative += int(w[j].any())
                wins = curve[:, :, 0].sum(0)
                signs = np.sign(wins[:, None] - wins[None, :])
                for k, m in enumerate((1, 0, -1)):
                    totals[k] += w[j, :n, :n].numpy()[signs == m].sum()
            b["rank_weight"] = w
    if not totals.sum():
        raise ValueError("no training pairs")
    for b in fork:
        if "rank_weight" in b:
            b["rank_weight"] /= float(totals.sum())
    return fork, {
        "menus": informative,
        "higher_equal_lower": (totals / totals.sum()).tolist(),
    }


def fit(name, smoke=None):
    import torch

    from loom_net import forward, groups

    state = readstate(BASE)
    net = network(BASE)[0]
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    natural, suffix, streams, stats = data(net, name, smoke)
    print(name, "batches", len(natural), len(suffix), stats, flush=True)
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[j]} for j, p in groups(net).items()]
    )
    params = [p for g in opt.param_groups for p in g["params"]]

    def route(b):
        return prepare(
            net,
            b,
            state["adapter"],
            state["gate"],
            cfg["scale"],
            state["edge"],
            cfg["gain"],
            state["mixer"],
            cfg["lambda"],
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    fork, info = ranks(net, natural, route, streams, ARMS.index(name))

    def run(backward):
        return step(net, (route(b) for b in (*natural, *suffix)), backward, sampler)

    history = []
    steps = 1 if smoke else STEPS
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        row = run(j < steps)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError(("behavior mismatch", row))
        row["rank"] = rank(net, fork, route, j < steps)
        row["slope"] = slope(net, fork)
        if row["slope"] > 1.00001:
            raise ValueError("draft score gain")
        history.append(row)
        print(name, j, row, flush=True)
        if j < steps:
            if j == 0 and not smoke:
                grad = {
                    k: x.grad.detach().clone()
                    for k, x in net.named_parameters()
                    if x.grad is not None
                }
                torch.save(grad, OUT / (name + ".grad"))
            _, row["fraction"], row["projection"] = update(
                net, opt, params, 0.0, lambda _: run(False), fork, True
            )
    if not smoke:
        save(
            name,
            net,
            state,
            {
                "steps": history,
                "comparisons": info,
                "observations": stats,
                "grad": digest(OUT / (name + ".grad")),
            },
        )


def small():
    from g22_data import Joy17RewardModel, label

    labels = json.loads((PREV / "start/labels.json").read_text())
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    judge = Joy17RewardModel()
    ys, locks = {}, {}
    seeds = [TRAIN[0], TRAIN[2]]
    for s in seeds:
        for h in ROLES:
            tag = f"{h}-{s}"
            _, locks[tag], ys[tag], _ = label(h, s, judge, labels[tag], cfg)
    fit("guide", (seeds, ys, locks))


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    if sys.argv[1:] == ["smoke"]:
        small()
    else:
        check_data()
        calibrate()
        for name in sys.argv[1:] or ARMS:
            if not (ROOT / MODELS[name] / "summary.json").exists():
                fit(name)
            validate(name)
