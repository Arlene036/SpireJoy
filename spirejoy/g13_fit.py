"""Joint clipped PPO, graph-conditioned logit mixing and graph-off fork supervision."""

import json
import sys
from pathlib import Path

from g4_fit import safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_collect import HIGH, ROOT, digest, write
from g9_collect import OUT as SOURCE
from g9_data import expand, training_data
from g10_edges import training
from g11_fit import update
from g12_boost import AMPLIFIED as GAIN
from g12_data import data12
from g12_fit import MIXER_LR, monitor
from g12_model import WIDTH, mix_logits, route
from g13_rank import ablate, contrast, fork, gradients, initialize
from g13_run import ARMS
from kg_fit import RATES, actor_files, step

ALPHA = 0.4
# Terminal JoyRM16 vs binary payment, centered and sampler-weighted vs absolute ranking.
CONFIG = {
    "amp": (True, True),
    "paired": (True, True),
    "binary": (False, True),
    "heavy": (True, False),
}


def fit(key, natural, *, save=True):
    import torch

    from loom_net import forward, groups

    joy, local = CONFIG[key]
    gain = GAIN * (2 if key == "amp" else 1)
    parts = training_data(natural, None, int(joy))
    net, v = network(HIGH)
    w = torch.nn.Parameter(v.clone())
    gate = torch.nn.Parameter(torch.zeros(20))
    edge = torch.nn.Parameter(torch.zeros(4, 256))
    mixer = torch.nn.Parameter(torch.zeros(2, WIDTH))
    components = groups(net)
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in components.items()]
        + [
            {"params": [edge], "lr": 0.002},
            {"params": [w], "lr": RATE},
            {"params": [gate], "lr": GATE_RATE},
            {"params": [mixer], "lr": MIXER_LR},
        ]
    )
    draft_params = components["draft"]
    if draft_params[0] is not net.draft_out.weight or len(draft_params) != 1:
        raise ValueError("unexpected parameter order")
    tracked = {"readout": draft_params, "graph": [edge, w, gate, mixer]}
    params = [p for g in opt.param_groups for p in g["params"]]
    draft = [b for b in parts if not b["route"]]
    scale = 4.0
    fraction = 1.0
    history = []

    def prepare(b, *, reverse=False, trial=None, multiplier=1):
        return route(
            net,
            b,
            w,
            gate,
            scale if trial is None else trial,
            edge,
            gain * multiplier,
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

    mass = initialize(net, draft, prepare, local)
    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (prepare(b) for b in parts), train, project)
        if not safe(row) or (not j and row["max_log_error"] > 0.003):
            raise ValueError("unsafe policy step")
        if train:
            ref_grad = {k: gradients(p) for k, p in tracked.items()}
        usage = monitor(net, draft, prepare)
        row.update(
            scale=scale,
            fraction=fraction,
            usage=usage,
            roles=ablate(net, draft, prepare, natural[2], scale),
            ranking=fork(net, draft, prepare, local, ALPHA, train),
        )
        if train:
            row["gradients"] = {
                k: contrast(ref_grad[k], gradients(p)) for k, p in tracked.items()
            }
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
            "mixer": mixer.detach(),
        },
        base / "joint.pt",
    )
    relation = {
        "rotate": False,
        "gain": gain,
        "edge": edge.tolist(),
        "projection": w.tolist(),
        "scale": scale,
        "gate": gate.tolist(),
    }
    relation["mixer"] = mixer.tolist()
    write(base / "relation.json", relation)
    ref = json.loads((ROOT / ARMS["boost"] / "summary.json").read_text())
    sources = {
        **ref["sources"],
        **{
            p: digest(Path(p))
            for p in (
                "g12_boost.py",
                "g13_fit.py",
                "g13_rank.py",
                "g13_run.py",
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
            "gain": gain,
            "key": key,
            "payment": "JoyRM16" if joy else "W",
            "start": digest(ROOT / HIGH / "joint.pt"),
            "adaptive": True,
            "mass": mass,
            "local": local,
            "coefficient": ALPHA,
            "blind": 0.5,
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
