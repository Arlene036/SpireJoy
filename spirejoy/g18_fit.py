"""Train with fresh combat feedback, controlling only the fork executor in the Joy comparison."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g4_fit import safe
from g7_fit import attach
from g8_data import targets, views
from g10_edges import bind
from g11_eval import wait_for
from g15_fit import (
    GAIN,
    GATE_RATE,
    MIXER_LR,
    RATE,
    RATES,
    STEPS,
    WIDTH,
    direct,
    explore,
    initialize,
    rank,
    sources,
    step,
    update,
)
from g15_model import mapped, prepare, project
from g16_factorial import inspect, network, panel
from g17_fit import ROOT
from g17_fit import model as previous
from g17_towers import group
from g18_collect import (
    ARMS,
    OUT,
    ROLES,
    START,
    TRAIN,
    WEIGHT,
    digest,
    plan,
    read,
    write,
)
from g18_data import manifest, receipt
from kg_fit import actor_files, batches


def model(k):
    return "g18_" + k


def column(k):
    return 0 if k == "win" else 2


def start(k):
    """Reconstitute exactly the policy used for the natural prefix, not the branch actor."""
    src = previous(ARMS[k][0])
    net, w = network(START)
    base = net.state_dict()
    newer = network(src)[0].state_dict()
    for name, v in newer.items():
        if group(name) == "combat":
            base[name] = v
        elif group(name) == "other" and not v.equal(base[name]):
            raise ValueError("shared prefix was not frozen")
    net.load_state_dict(base)
    return net, w


def meta(k):
    folder = ROOT / model(k)
    return {
        "treatment": k,
        "column": column(k),
        "training": digest(receipt(k)),
        "steps": STEPS,
        "prior": WEIGHT,
        "executor": digest(ROOT / previous(ARMS[k][0]) / "joint.pt"),
        "parent": digest(ROOT / START / "joint.pt"),
        "optimizer": sources(),
        "code": {
            f: digest(Path(f))
            for f in (
                "g18_fit.py",
                "g18_data.py",
                "g18_collect.py",
                "g16_factorial.py",
                "g17_towers.py",
            )
        },
        "actors": [digest(f) for f in actor_files(folder)],
        "state": digest(folder / "joint.pt"),
        "config": digest(folder / "relation.json"),
    }


def validated(k):
    path = ROOT / model(k)
    if meta(k) != json.loads((path / "summary.json").read_text()):
        raise ValueError("stale model")
    return json.loads((path / "relation.json").read_text())


def export(k, net, tensors, scale, history, stats):
    import torch

    folder = ROOT / model(k)
    folder.mkdir(exist_ok=True)
    for i, f in enumerate(actor_files(folder)):
        net.export(f, i == 1, model(k), draft=i == 2)
    arrays = {key: value.detach() for key, value in tensors.items()}
    torch.save({"model": net.state_dict(), **arrays}, folder / "joint.pt")
    write(
        folder / "relation.json",
        {
            "gain": GAIN,
            "scale": scale,
            "lambda": WEIGHT,
            "rotate": False,
            **{
                ("projection" if p == "adapter" else p): v.tolist()
                for p, v in arrays.items()
            },
        },
    )
    info = meta(k)
    write(
        Path(f"results/graph18-fit-{k}.json"),
        {"meta": info, "counts": stats, "steps": history},
    )
    write(folder / "summary.json", info)


def load(net, k, *, labels=None, seeds=TRAIN):
    """Only natural trajectories enter PPO. Fork returns label the menu ranker."""
    folder = OUT / k
    if labels is None:
        if (
            plan() != json.loads((OUT / "plan.json").read_text())
            or manifest(k) != json.loads(receipt(k).read_text())["inputs"]
        ):
            raise ValueError("rollout mismatch")
        labels = json.loads((folder / "labels.json").read_text())
    stats = {h: Counter() for h in ROLES}
    raw, menus, pay, pairs = {}, {}, {}, {}
    samples = []
    for s in seeds:
        for h, hero in enumerate(ROLES):
            tag = f"{hero}-{s}"
            y = labels[tag]
            src = folder / (tag + ".gz")
            if y["files"] != [
                digest(src.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")
            ]:
                raise ValueError("modified sample")
            g = read(src)[0]
            key = h, s
            pay[key] = y["natural"]
            for i, roots in y["roots"].items():
                v = np.array(roots)
                if v.ndim != 3 or v.shape[0] != 2 or v.shape[2] != 3:
                    raise ValueError("incomplete ranking")
                pairs[key, int(i)] = v.mean(0)
            rows, context = views(g, hero, s, src.with_suffix(".bin"), stats[hero])
            menus.update({(key, i): m for i, m in context.items()})
            for route, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, route, 108])
                n = len(rows[route])
                for i in rng.choice(n, min(n, cap or n), replace=False):
                    r = rows[route][i]
                    if not route:
                        raw[key, r["index"]] = r
                    stats[hero][str(route)] += 1
                    samples.append(
                        {
                            "key": key,
                            "route": route,
                            "raw": r,
                            "adv": 0.0,
                            "bias": np.zeros_like(r["logits"]),
                        }
                    )
    for r in samples:
        r["weight"] = 0.5 / stats[ROLES[r["key"][0]]][str(r["route"])]
    parts = batches(net, samples)
    ordered = iter(sorted(samples, key=lambda t: (t["route"], t["raw"]["n_tok"])))
    for j, b in enumerate(parts):
        b["ids"] = []
        for a in b["action"].tolist():
            r = next(ordered)
            if r["raw"]["a"] != a or r["route"] != b["route"]:
                raise ValueError("learner row misalignment")
            b["ids"].append((r["key"], r["raw"]["index"]))
        if not b["route"]:
            parts[j] = mapped(attach(b, menus), menus)
    if next(ordered, None) is not None:
        raise ValueError("missing row")
    bind(net, parts, raw, menus)
    targets(parts, pay, pairs, column(k))
    return parts, stats


def train(k, net, template, parts, stats, probe, *, save=True, steps=STEPS):
    import torch

    from loom_net import forward, groups

    with torch.no_grad():
        fork = [
            {**b, "old": explore(forward(net, b)[0], b).log_softmax(1)}
            for b in parts
            if not b["route"]
        ]
    tensors = {
        name: torch.nn.Parameter(torch.zeros(shape))
        for name, shape in (
            ("adapter", template.shape),
            ("gate", (20,)),
            ("edge", (4, 256)),
            ("mixer", (2, WIDTH)),
        )
    }
    w, gate, edge, mixer = tensors.values()
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[j]} for j, p in groups(net).items()]
        + [
            {"params": [x], "lr": v}
            for x, v in [(edge, 0.002), (w, RATE), (gate, GATE_RATE), (mixer, MIXER_LR)]
        ]
    )
    params = [p for g in opt.param_groups for p in g["params"]]
    scale = 4.0
    initialize(net, fork)
    for b in fork:
        b["full_initial"] = direct(b, b["initial"], WEIGHT)

    def route(b, trial=None):
        return prepare(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            edge,
            GAIN,
            mixer,
            WEIGHT,
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    def evaluate(t):
        return step(net, (route(b, t) for b in parts), False, sampler)

    history = []
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), j < steps, sampler)
        if not safe(row) or (not j and row["max_log_error"] > 0.003):
            raise ValueError(("PPO mismatch", row))
        row["rank"] = rank(net, fork, route, j < steps)
        if probe is not None:
            row["panel"] = inspect(net, route, probe)[0]
        print(k, j, row, flush=True)
        history.append(row)
        if j < steps:
            scale, row["fraction"] = update(opt, params, scale, evaluate)
    if save:
        if probe is None or steps != STEPS:
            raise ValueError("incomplete training")
        export(k, net, tensors, scale, history, stats)
    return history


def main():
    import torch

    torch.set_num_threads(3)
    probe = panel()
    for k in [x for x in sys.argv[1:] if x in ARMS] or ARMS:
        wait_for(receipt(k))
        if (ROOT / model(k) / "summary.json").exists():
            validated(k)
            continue
        net, v = start(k)
        train(k, net, v, *load(net, k), probe)


if __name__ == "__main__":
    main()
