"""Joint clipped PPO, graph-conditioned logit mixing and graph-off fork supervision."""

import json
import sys
from pathlib import Path

from g4_fit import RANK, safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_collect import HIGH, ROOT, digest, write
from g9_collect import OUT as SOURCE
from g9_data import expand, training_data
from g10_edges import training
from g11_fit import GAIN, update
from g12_data import data12
from g12_model import WIDTH, logits, mix_logits, route
from g12_run import ARMS
from kg_fit import RATES, actor_files, step

# Binary and Joy share identical interventions except for terminal supervision.
CONFIG = {
    "direct": (True, False, 0.0),
    "focus": (True, True, 0.0),
    "joint": (True, True, 0.5),
    "win": (False, True, 0.5),
}
MIXER_LR = 0.032


def fork(net, draft, prepare, blind, train):
    import torch
    from torch.nn.functional import softplus

    from loom_net import forward

    total = 0.0
    with torch.set_grad_enabled(train):
        for b in draft:
            if b["pref"] is None:
                continue
            raw = forward(net, b)[0]
            z = logits(net, prepare(b), raw)[0]

            def loss(score, weight=b["pref"]):
                return (weight * softplus(score[:, None, :] - score[:, :, None])).sum()

            term = (1.0 - blind) * loss(z)
            if blind:
                term = term + blind * loss(raw)
            if train:
                (RANK * term).backward()
            total += float(term.detach())
    return total


def monitor(net, draft, prepare):
    import torch

    from loom_net import forward

    counts = {
        k: 0
        for k in (
            "menus",
            "changed",
            "high",
            "high_changed",
            "reversed",
            "mixer_only",
            "gap_only",
            "covered",
            "credit_pos",
            "stronger",
        )
    }
    with torch.no_grad():
        for b in draft:
            raw = forward(net, b)[0]
            batch = prepare(b)
            z, info = logits(net, batch, raw)
            bypass = forward(net, batch)[0]
            rev = logits(net, prepare(b, reverse=True), raw)[0]
            pick = z.argmax(1)
            before = raw.argmax(1)
            diff = pick != before
            margin = -raw.topk(2).values.diff(dim=1).squeeze(1) * 1.5
            high = (margin >= 3) & (b["legal"].sum(1) > 1)
            counts["menus"] += len(pick)
            counts["changed"] += int(diff.sum())
            counts["high"] += int(high.sum())
            counts["high_changed"] += int((diff & high).sum())
            counts["reversed"] += int((pick != rev.argmax(1)).sum())
            counts["mixer_only"] += int((pick != bypass.argmax(1)).sum())
            active = b["graph"].ne(0.0).any(-1) & b["legal"]
            counts["covered"] += int(active.sum())
            if info is not None:
                a, c = info
                counts["stronger"] += int(((a > 1.0e-6) & active).sum())
                counts["credit_pos"] += int(((c > 1.0e-6) & active).sum())
                base = bypass + (bypass - raw) * a
                counts["gap_only"] += int((pick != base.argmax(1)).sum())
    return counts


def fit(key, natural, *, save=True):
    import torch

    from loom_net import forward, groups

    joy, adaptive, blind = CONFIG[key]
    parts = training_data(natural, None, int(joy))
    net, v = network(HIGH)
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20))
    edge = torch.nn.Parameter(torch.zeros(4, 256))
    mixer = torch.nn.Parameter(torch.zeros(2, WIDTH)) if adaptive else None
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [
            {"params": [edge], "lr": 0.002},
            {"params": [w], "lr": RATE},
            {"params": [gate], "lr": GATE_RATE},
        ]
        + ([{"params": [mixer], "lr": MIXER_LR}] if adaptive else [])
    )
    params = [p for g in opt.param_groups for p in g["params"]]
    draft = [b for b in parts if not b["route"]]
    scale = 4.0
    fraction = 1.0
    history = []

    def prepare(b, *, reverse=False, trial=None):
        return route(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            edge,
            GAIN,
            mixer,
            reverse=reverse,
        )

    def project(z, b):
        if "mixer" in b:
            raw = forward(net, b["plain"])[0]
            z = mix_logits(z, raw, b)[0]
        return explore(z, b)

    def evaluate(proposal):
        return step(net, (prepare(b, trial=proposal) for b in parts), False, project)

    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (prepare(b) for b in parts), train, project)
        if not safe(row) or (not j and row["max_log_error"] > 0.003):
            raise ValueError("unsafe policy step")
        if train:
            row.update(
                edge_ppo_grad=float(edge.grad.norm()), gate_grad=float(gate.grad.norm())
            )
            if adaptive:
                reference = mixer.grad.clone()
                row["mixer_ppo"] = reference.norm(dim=1).tolist()
        usage = monitor(net, draft, prepare)
        row.update(
            scale=scale,
            fraction=fraction,
            usage=usage,
            ranking=fork(net, draft, prepare, blind, train),
        )
        if train and adaptive:
            row["mixer_fork"] = (mixer.grad - reference).norm(dim=1).tolist()
        history.append(row)
        print(key, j, scale, fraction, usage, flush=True)
        if train:
            scale, fraction = update(opt, params, scale, evaluate)

    if not save:
        return history
    base = ROOT / ARMS[key]
    base.mkdir(exist_ok=True)
    if (base / "summary.json").exists():
        raise FileExistsError(base)
    files = actor_files(base)
    for i, f in enumerate(files):
        net.export(f, i == 1, ARMS[key], draft=i == 2)
    torch.save(
        {
            "edge": edge.detach(),
            "model": net.state_dict(),
            "adapter": w.detach(),
            "gate": gate.detach(),
            "mixer": mixer.detach() if adaptive else None,
        },
        base / "joint.pt",
    )
    relation = {
        "rotate": False,
        "gain": GAIN,
        "edge": edge.tolist(),
        "projection": w.tolist(),
        "scale": scale,
        "gate": gate.tolist(),
    }
    if adaptive:
        relation["mixer"] = mixer.tolist()
    write(base / "relation.json", relation)
    ref = json.loads((ROOT / ARMS["prior"] / "summary.json").read_text())
    sources = {
        **ref["sources"],
        **{
            p: digest(Path(p))
            for p in (
                "g11_fit.py",
                "g11_extra.py",
                "g12_build.py",
                "g12_collect.py",
                "g12_model.py",
                "g12_run.py",
                "g12_data.py",
                "g12_fit.py",
                "knowledge/mixer12.rs",
            )
        },
    }
    write(
        base / "summary.json",
        {
            "actors": list(map(digest, files)),
            "relation": digest(base / "relation.json"),
            "sample": digest(SOURCE / "lock.json"),
            "data": natural[-1],
            "gain": GAIN,
            "key": key,
            "payment": "JoyRM16" if joy else "W",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "adaptive": adaptive,
            "blind": blind,
            "history": history,
            "sources": sources,
        },
    )


def main(keys):
    import torch

    torch.set_num_threads(4)
    net = network(HIGH)[0]
    data = expand(net)
    training(net, data)
    natural = data12(data)
    for key in keys:
        fit(key, natural)


if __name__ == "__main__":
    main(sys.argv[1:] or CONFIG)
