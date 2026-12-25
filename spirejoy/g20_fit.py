"""Joint policy training. Vary only how need groups on the same edges are tagged."""

import json
import sys
from pathlib import Path

import g19_fit as prev
import g20_aux as aux
from g18_loss import Panel, describe
from g18_loss import evaluate as scores
from g19_fit import (
    ROOT,
    STEPS,
    WEIGHT,
    WIDTH,
    base,
    digest,
    direct,
    explore,
    initialize,
    project,
    safe,
    step,
    write,
)

ARMS = ("typed", "plain", "shuffle")


def model(k):
    if k not in ARMS:
        raise ValueError(k)
    return "g20_" + k


def meta(k):
    path = ROOT / model(k)
    return {
        "arm": k,
        "reference": prev.meta("guide"),
        "auxiliary_inputs": {
            key: digest(Path("results") / f"graph20-labels-{key}.json")
            for key in aux.TRAINING
        },
        "code": {
            file: digest(Path(file))
            for file in (
                "g20_fit.py",
                "g20_aux.py",
                "g20_data.py",
                "g18_typed.py",
                "loom_net.py",
            )
        },
        "actors": [digest(f) for f in prev.actor_files(path)],
        "state": digest(path / "joint.pt"),
        "config": digest(path / "relation.json"),
        "decoder": digest(path / "decoder.pt"),
    }


def validated(k):
    path = ROOT / model(k)
    if meta(k) != json.loads((path / "summary.json").read_text()):
        raise ValueError("stale fit")
    return json.loads((path / "relation.json").read_text())


def export(k, net, tensors, scale, history, details, decoder):
    import torch

    path = ROOT / model(k)
    path.mkdir(parents=True, exist_ok=True)
    for j, file in enumerate(prev.actor_files(path)):
        net.export(file, j == 1, model(k), draft=j == 2)
    arrays = {key: v.detach() for key, v in tensors.items()}
    torch.save({"model": net.state_dict(), **arrays}, path / "joint.pt")
    torch.save(decoder.state_dict(), path / "decoder.pt")
    write(
        path / "relation.json",
        {
            "gain": prev.GAIN,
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
        Path(f"results/graph20-fit-{k}.json"),
        {"meta": info, "counts": details, "steps": history},
    )
    write(path / "summary.json", info)


def fit(k, net, template, parts, stats, panel, pairs):
    import torch

    from loom_net import forward, groups

    samples = aux.chunks(pairs, k)
    decoder = aux.prefit(net, samples)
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
    group = groups(net)
    opt = torch.optim.Adam(
        [{"params": p, "lr": prev.RATES[j]} for j, p in group.items()]
        + [
            {"params": [x], "lr": lr}
            for x, lr in [
                (edge, 0.002),
                (w, prev.RATE),
                (gate, prev.GATE_RATE),
                (mixer, prev.MIXER_LR),
            ]
        ]
    )
    params = [p for g in opt.param_groups for p in g["params"]]
    supervised = {
        "build": group["build"],
        "early": [edge],
        "projection": [w],
        "gate": [gate],
    }
    initialize(net, fork)
    reliability = prev.shrink(fork, True)
    for b in fork:
        b["full_initial"] = direct(b, b["initial"], WEIGHT)
    scale = 4.0

    def route(b, trial=None):
        return prev.prepare(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            edge,
            prev.GAIN,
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
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), j < STEPS, sampler)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError(("PPO mismatch", row))
        row["rank"] = prev.rank(net, fork, route, j < STEPS)
        row["aux"] = aux.backward(net, route, decoder, samples, supervised, j < STEPS)
        row["train_slope"] = prev.slope(net, fork)
        if row["train_slope"] > 1.00001:
            raise ValueError("projection failed")
        if j in (0, STEPS):
            values = scores(net, route, panel)
            if not j:
                initial = values[0]
            row["panel"] = describe(initial, *values, panel.support, panel.mask)
        if j < STEPS:
            scale, row["fraction"], row["projection"] = prev.update(
                net, opt, params, scale, evaluate, fork, True
            )
        print(k, j, row["values"][0], row.get("fraction"), row["aux"], flush=True)
        history.append(row)
    export(
        k,
        net,
        tensors,
        scale,
        history,
        {
            "natural": stats,
            "pair_counts": list(aux.counts(samples)),
            "reliability": reliability,
        },
        decoder,
    )
    validated(k)


def main():
    import torch

    torch.set_num_threads(2)
    prev.validated("guide")
    panel = Panel()
    pairs = aux.structure(aux.TRAINING)
    data = None
    for k in sys.argv[1:] or ARMS:
        if (ROOT / model(k) / "summary.json").exists():
            validated(k)
            continue
        net, template = base.start("guide")
        if data is None:
            data = base.load(net, "guide")
        fit(k, net, template, *data, panel, pairs)


if __name__ == "__main__":
    main()
