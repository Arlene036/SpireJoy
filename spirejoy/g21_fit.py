"""Two consecutive on-policy updates, freezing the graph, then crossing the final towers."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_fit import RATES, STEPS, actor_files, explore, rank, safe, step
from g15_model import predict, prepare, project
from g17_towers import group
from g19_fit import agreement, slope, update
from g21_batches import data
from g21_collect import ARMS, BASE, ROLES, ROOT, digest, write
from g21_data import receipt
from g21_data import validate as check_data

FIT = {
    "g21_first": ("start", 2),
    "g21_w1": ("start", 0),
    "g21_joint": ("fresh", 2),
    "g21_win": ("winfresh", 0),
}
CROSS = {"g21_combat": "combat", "g21_build": "build"}


def readstate(label):
    import torch

    return torch.load(ROOT / label / "joint.pt", weights_only=True, map_location="cpu")


def meta(name):
    folder = ROOT / name
    if name in CROSS:
        inputs = {
            "tower": CROSS[name],
            "joint": digest(ROOT / "g21_joint" / "summary.json"),
            "base": digest(ROOT / BASE / "summary.json"),
        }
    else:
        k, col = FIT[name]
        inputs = {
            "arm": k,
            "reward_column": col,
            "data": digest(receipt(k)),
            "parent": digest(ROOT / ARMS[k][0] / "summary.json"),
            "steps": STEPS,
            "rates": RATES,
        }
    return {
        "name": name,
        "inputs": inputs,
        "actors": [digest(p) for p in actor_files(folder)],
        "state": digest(folder / "joint.pt"),
        "config": digest(folder / "relation.json"),
        "code": {
            p: digest(Path(p + ".py"))
            for p in (
                "g21_fit",
                "g21_batches",
                "g21_data",
                "g19_fit",
                "g15_fit",
                "g15_model",
                "kg_fit",
                "loom_net",
                "g17_fit",
                "g8_data",
            )
        },
    }


def validate(name):
    folder = ROOT / name
    if name not in FIT and name not in CROSS:
        raise KeyError(name)
    if json.loads((folder / "summary.json").read_text()) != meta(name):
        raise ValueError("model changed")
    if digest(folder / "relation.json") != digest(ROOT / BASE / "relation.json"):
        raise ValueError("must not adapt prior")
    return json.loads((folder / "relation.json").read_text())


def save(name, net, state, details):
    import torch

    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    for i, f in enumerate(actor_files(folder)):
        net.export(f, i == 1, name, draft=i == 2)
    anch = readstate(BASE)
    for p in ("edge", "adapter", "mixer", "gate"):
        if not torch.equal(state[p], anch[p]):
            raise ValueError("moved graph")
    changes = Counter()
    for key, v in net.state_dict().items():
        if not torch.equal(v, anch["model"][key]):
            changes[group(key)] += 1
    expected = {CROSS[name]} if name in CROSS else {"build", "combat"}
    if set(changes) != expected:
        raise ValueError(("bad tower identity", changes))
    torch.save({**state, "model": net.state_dict()}, folder / "joint.pt")
    write(
        folder / "relation.json",
        json.loads((ROOT / BASE / "relation.json").read_text()),
    )
    info = meta(name)
    write(
        Path(f"results/graph21-{name[4:]}.json"),
        {"meta": info, "changes": changes, **details},
    )
    write(folder / "summary.json", info)


def cross(name):
    validate("g21_joint")
    state = readstate(BASE)
    net = network(BASE)[0]
    dst = readstate("g21_joint")["model"]
    hybrid = {
        p: (dst[p] if group(p) == CROSS[name] else v) for p, v in state["model"].items()
    }
    net.load_state_dict(hybrid)
    save(name, net, state, {"tower": CROSS[name]})


def ranks(net, natural, route, streams, col):
    import torch

    from loom_net import forward

    fork = [dict(b) for b in natural if not b["route"]]
    total = 0.0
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
                        raise ValueError("target without fork")
                    continue
                y = streams[key][:, :, col]
                n = y.shape[1]
                gap = y[:, :, None] - y[:, None, :]
                if not np.array_equal(
                    w[j, :n, :n].numpy() > 0, y.mean(0)[:, None] > y.mean(0)[None, :]
                ):
                    raise ValueError("different pair")
                w[j, :n, :n] *= torch.as_tensor(agreement(*gap), dtype=w.dtype)
                informative += int(w[j].any())
            total += float(w.sum())
            b["rank_weight"] = w
    if not total:
        raise ValueError("no contrasts")
    for b in fork:
        if "rank_weight" in b:
            b["rank_weight"] /= total
    return fork, informative


def train(name, smoke=None):
    import torch

    from loom_net import forward, groups

    k, col = FIT[name]
    parent = ARMS[k][0]
    state = readstate(parent)
    net = network(parent)[0]
    r = json.loads((ROOT / parent / "relation.json").read_text())
    natural, suffix, streams, stat = data(
        net, k, col, check=smoke is None, subset=smoke
    )
    print(name, "batches", len(natural), len(suffix), stat, flush=True)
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
            r["scale"],
            state["edge"],
            r["gain"],
            state["mixer"],
            r["lambda"],
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    fork, info = ranks(net, natural, route, streams, col)
    parts = natural + suffix

    def evaluate(_t):
        return step(net, (route(b) for b in parts), False, sampler)

    history = []
    steps = 1 if smoke else STEPS
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), j < steps, sampler)
        if not safe(row) or not j and row["max_log_error"] > 0.003:
            raise ValueError(("PPO alignment", row))
        row["rank"] = rank(net, fork, route, j < steps)
        row["slope"] = slope(net, fork)
        if row["slope"] > 1.00001:
            raise ValueError("draft gain")
        print(name, j, row, flush=True)
        history.append(row)
        if j < steps:
            _, row["fraction"], row["projection"] = update(
                net, opt, params, 0.0, evaluate, fork, True
            )
    if not smoke:
        save(
            name,
            net,
            state,
            {"steps": history, "informative": info, "observations": stat},
        )


def smoke():
    from g21_data import Joy17RewardModel, label

    judge = Joy17RewardModel()
    seeds = ARMS["start"][2][:4]
    labels = {f"{h}-{s}": label("start", h, s, judge) for s in seeds for h in ROLES}
    train("g21_first", (labels, seeds))


def main():
    import torch

    torch.set_num_threads(3)
    for arg in sys.argv[1:]:
        if arg == "smoke":
            smoke()
            continue
        name = "g21_" + arg
        if name in FIT:
            check_data(FIT[name][0])
        if not (ROOT / name / "summary.json").exists():
            if name in CROSS:
                cross(name)
            else:
                train(name)
        validate(name)


if __name__ == "__main__":
    main()
