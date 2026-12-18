"""Joint policy learning on new simulations with an optional conditional graph."""

import sys
from collections import Counter
from pathlib import Path

from g4_fit import safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_data import training_data
from g11_fit import update
from g12_fit import MIXER_LR
from g12_model import WIDTH
from g13_rank import contrast, gradients, objective
from g14_collect import OUT, ROOT, START, digest, write
from g14_data import load
from g14_model import predict, prepare, project
from kg_fit import RATES, actor_files, step

# Terminal JoyRM vs W. None uses joint card+skip scores, zero disables all graph input.
CONFIG = {
    "split": (True, 1.0),
    "win": (False, 1.0),
    "flat": (True, None),
    "zero": (True, 0.0),
    "strong": (True, 4.0),
    "strongW": (False, 4.0),
}
GAIN = 128.0
ALPHA = 0.4


def initialize(net, draft):
    import torch

    from loom_net import forward

    mass = 0.0
    valid = 0
    cc = 0
    with torch.no_grad():
        for b in draft:
            raw = forward(net, b)[0]
            b["initial"] = raw
            prob = explore(raw, b).exp()
            torch.testing.assert_close(prob, b["old"].exp(), rtol=0.003, atol=0.001)
            if b["pref"] is None:
                continue
            factor = (
                (prob[:, :, None] + prob[:, None, :])
                * b["legal"].sum(1)[:, None, None]
                / 2
            )
            weight = b["pref"] * (0.5 + 0.5 * factor)
            b["rank_weight"] = weight
            valid += int((weight.sum((1, 2)) > 0).sum())
            card = b["kind"] == 17
            cc += float(weight[card[:, :, None] & card[:, None, :]].sum())
            mass += float(weight.sum())
    if not mass:
        raise ValueError("no actionable fork outcomes")
    for b in draft:
        if "rank_weight" in b:
            b["rank_weight"] /= mass
    return {"informative": valid, "card_mass": cc / mass}


def rank(net, draft, route, train):
    import torch

    from loom_net import forward

    total = 0.0
    with torch.set_grad_enabled(train):
        for b in draft:
            if b["pref"] is None:
                continue
            raw = forward(net, b)[0]
            policy = predict(net, route(b), raw)
            # Relative score movement on both paths, conditional on real fork outcomes.
            term = 0.5 * sum(
                objective(z, b["initial"], b["rank_weight"], True)
                for z in (policy, raw)
            )
            if train:
                (ALPHA * term).backward()
            total += float(term.detach())
    return total


def audit(net, draft, route, pairs, conditional):
    import torch

    from loom_net import forward

    counts = [Counter(), Counter()]
    error = 0.0
    with torch.no_grad():
        for b in draft:
            raw = forward(net, b)[0]
            routed = route(b)
            z = forward(net, routed)[0] if "mixer" in routed else raw
            joint = project(z, raw, routed)
            greedy = project(z, raw, routed, greedy=True)
            rev = predict(net, route(b, reverse=True), raw, greedy=True)
            kind = b["kind"]
            prob, before = [explore(x, b).exp() for x in (joint, raw)]
            tv = (prob - before).abs().sum(1) * 0.5
            diff = ((prob - before) * (kind == 18)).sum(1)
            error = max(error, float(diff.abs().max()))
            for i, k in enumerate(b["ids"]):
                f, v, r = (
                    int(greedy[i].argmax()),
                    int(raw[i].argmax()),
                    int(rev[i].argmax()),
                )
                a = counts[k[0][0]]
                a.update(
                    menus=1,
                    changed=int(f != v),
                    switched_skip=int((kind[i, f] == 18) != (kind[i, v] == 18)),
                    reversed=int(f != r),
                    tv=float(tv[i]),
                    skip=int(kind[i, f] == 18),
                    changed_parent=int(f != int(b["initial"][i].argmax())),
                )
                if k in pairs:
                    y = pairs[k]
                    a.update(
                        roots=1,
                        chosen=float(y[f, 1]),
                        without=float(y[v, 1]),
                        chosen_win=int(y[f, 0] * 2),
                        without_win=int(y[v, 0] * 2),
                    )
    if conditional and (error > 2e-5 or any(row["switched_skip"] for row in counts)):
        raise ValueError("graph leaked into skip decision")
    return {"roles": counts, "max_skip_error": error}


def sources():
    return {
        f: digest(Path(f))
        for f in (
            "g14_fit.py",
            "g14_data.py",
            "g14_model.py",
            "g14_collect.py",
            "g12_model.py",
            "g10_edges.py",
            "g13_rank.py",
            "kg_fit.py",
            "loom_net.py",
            "g8_data.py",
            "g9_data.py",
            "g11_fit.py",
            "g8_fit.py",
            "g7_fit.py",
        )
    }


def fit(key, natural, *, save=True):
    import torch

    from loom_net import forward, groups

    joy, strength = CONFIG[key]
    enabled = strength != 0
    parts = training_data(natural, None, int(joy))
    net, v = network(START)
    w = torch.nn.Parameter(torch.zeros_like(v))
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
    tracked = {"readout": components["draft"]}
    if enabled:
        tracked.update(graph=[edge, w, gate, mixer])
    params = [p for g in opt.param_groups for p in g["params"]]
    draft = [b for b in parts if not b["route"]]
    scale, fraction = 4.0, 1.0
    history = []

    def route(b, *, reverse=False, trial=None):
        proposed = scale if trial is None else trial
        return prepare(
            net,
            b,
            w,
            gate,
            proposed if enabled else 0,
            edge,
            GAIN,
            mixer,
            strength,
            reverse=reverse,
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    def evaluate(proposal):
        return step(net, (route(b, trial=proposal) for b in parts), False, sampler)

    mass = initialize(net, draft)
    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), train, sampler)
        if not safe(row) or (not j and row["max_log_error"] > 0.003):
            raise ValueError(("unsafe policy step", key, j, row))
        if train:
            ref_grad = {k: gradients(p) for k, p in tracked.items()}
        row.update(
            scale=scale if enabled else 0.0,
            fraction=fraction,
            usage=audit(net, draft, route, natural[2], strength is not None),
            ranking=rank(net, draft, route, train),
        )
        if train:
            row["gradients"] = {
                k: contrast(ref_grad[k], gradients(p)) for k, p in tracked.items()
            }
        history.append(row)
        print(key, j, scale, fraction, row["values"][0], row["usage"], flush=True)
        if train:
            scale, fraction = update(opt, params, scale, evaluate)
    if not save:
        return history
    name = key + "14"
    base = ROOT / name
    base.mkdir(exist_ok=True)
    if (base / "summary.json").exists():
        raise FileExistsError(base)
    relation = {
        "rotate": False,
        "gain": GAIN if enabled else 0,
        "edge": edge.tolist(),
        "projection": w.tolist(),
        "scale": scale if enabled else 0,
        "gate": gate.tolist(),
        "mixer": mixer.tolist(),
        "conditional": strength,
    }
    files = actor_files(base)
    for i, f in enumerate(files):
        net.export(f, i == 1, name, draft=i == 2)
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
    write(base / "relation.json", relation)
    write(
        base / "summary.json",
        {
            "actors": list(map(digest, files)),
            "weights": digest(base / "joint.pt"),
            "relation": digest(base / "relation.json"),
            "sampling": digest(OUT / "sampling.json"),
            "data": digest(OUT / "inputs.json"),
            "coverage": natural[-1],
            "key": key,
            "payment": "JoyRM16" if joy else "W",
            "conditional": strength,
            "start": digest(ROOT / START / "joint.pt"),
            "mass": mass,
            "coefficient": ALPHA,
            "history": history,
            "sources": sources(),
        },
    )


def main(keys):
    import torch

    torch.set_num_threads(4)
    data = load(network(START)[0])
    for k in keys:
        fit(k, data)


if __name__ == "__main__":
    main(sys.argv[1:] or CONFIG)
