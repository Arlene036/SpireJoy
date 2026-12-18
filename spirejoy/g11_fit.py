"""Fit graph direction independently from the shared association, with a matched 32x win control."""

import json
import sys
from pathlib import Path

from g4_fit import order, safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_collect import HIGH, OUT, ROOT, digest, write
from g9_data import expand, training_data
from g10_edges import adapt, training
from g10_fit import monitor
from g11_extra import merged
from g11_run import ARMS
from kg_fit import RATES, actor_files, step

GAIN = 32.0
CONFIG = {
    "win": (False, False, False),
    "split": (True, True, False),
    "deep": (True, True, True),
    "wdeep": (False, True, True),
}


def materialize(par, split):
    """Rows 0/1 are shared/directional additive terms. Rows 2/3 modulate the target."""
    if not split:
        return par
    import torch

    common = 0.5 * par[0::2]
    direction = 1.5 * par[1::2]
    return torch.stack((common + direction, common - direction), dim=1).flatten(0, 1)


def update(opt, params, scale, evaluate):
    import torch

    with torch.no_grad():
        before = [p.clone() for p in params]
        opt.step()
        after = [p.clone() for p in params]
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
            for p, a, c in zip(params, before, after, strict=True):
                p.copy_(a.lerp(c, fraction))
            if safe(evaluate(scale + fraction)):
                return scale + fraction, fraction
    raise ValueError("failed to restore previous safe policy")


def fit(key, natural):
    import torch

    from loom_net import groups

    joy, split, extended = CONFIG[key]
    if extended != ("extra" in natural[-1]):
        raise ValueError("wrong ranking dataset")
    parts = training_data(natural, None, int(joy))
    net, v = network(HIGH)
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20))
    edge = torch.nn.Parameter(torch.zeros(4, 256))
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [
            {"params": [edge], "lr": 0.002},
            {"params": [w], "lr": RATE},
            {"params": [gate], "lr": GATE_RATE},
        ]
    )
    params = [p for group in opt.param_groups for p in group["params"]]
    draft = [b for b in parts if not b["route"]]
    scale = 4.0
    fraction = 1.0
    history = []

    def route(b, *, cut=False, reverse=False, trial=None):
        return adapt(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            materialize(edge, split),
            0.0 if cut else GAIN,
            reverse,
        )

    def evaluate(proposal):
        return step(net, (route(b, trial=proposal) for b in parts), False, explore)

    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), train, explore)
        if not safe(row) or (j == 0 and row["max_log_error"] > 0.003):
            raise ValueError("policy drift")
        if train:
            row.update(
                ppo_grad=float(w.grad.norm()),
                gate_grad=float(gate.grad.norm()),
                edge_ppo_grad=float(edge.grad.norm()),
            )
            if split:
                row["direction_ppo_grad"] = float(edge.grad[1::2].norm())
                row["common_ppo_grad"] = float(edge.grad[::2].norm())
        usage = monitor(net, draft, route)
        reference = edge.grad.clone() if train else None
        row.update(
            scale=scale,
            fraction=fraction,
            usage=usage,
            ranking=order(net, (route(b) for b in draft), train),
        )
        if train:
            row["edge_fork_grad"] = float((edge.grad - reference).norm())
            if split:
                row["direction_fork_grad"] = float((edge.grad - reference)[1::2].norm())
        history.append(row)
        print(key, j, scale, fraction, usage, flush=True)
        if train:
            scale, fraction = update(opt, params, scale, evaluate)

    base = ROOT / ARMS[key]
    base.mkdir(exist_ok=True)
    if (base / "summary.json").exists():
        raise FileExistsError(base)
    files = actor_files(base)
    for i, f in enumerate(files):
        net.export(f, i == 1, ARMS[key], draft=i == 2)
    effective = materialize(edge.detach(), split)
    torch.save(
        {
            "edge": effective,
            "latent": edge.detach(),
            "model": net.state_dict(),
            "adapter": w.detach(),
            "gate": gate.detach(),
        },
        base / "joint.pt",
    )
    write(
        base / "relation.json",
        {
            "rotate": False,
            "gain": GAIN,
            "edge": effective.tolist(),
            "projection": w.detach().tolist(),
            "scale": scale,
            "gate": gate.detach().tolist(),
        },
    )
    ref = json.loads((ROOT / ARMS["joy"] / "summary.json").read_text())
    sources = {
        **ref["sources"],
        **{p: digest(Path(p)) for p in ("g11_fit.py", "g11_run.py", "g11_extra.py")},
    }
    write(
        base / "summary.json",
        {
            "actors": list(map(digest, files)),
            "relation": digest(base / "relation.json"),
            "sample": digest(OUT / "lock.json"),
            "data": natural[-1],
            "gain": GAIN,
            "key": key,
            "payment": "JoyRM16" if joy else "W",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "split": split,
            "history": history,
            "sources": sources,
        },
    )


def main(keys):
    import torch

    torch.set_num_threads(3)
    net = network(HIGH)[0]
    data = expand(net)
    training(net, data)
    deep = None
    for key in keys:
        if CONFIG[key][2] and deep is None:
            deep = merged(data)
        fit(key, deep if CONFIG[key][2] else data)


if __name__ == "__main__":
    main(sys.argv[1:] or CONFIG)
