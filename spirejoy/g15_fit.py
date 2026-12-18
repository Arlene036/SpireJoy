"""Increase graph influence within a common KL budget, without rewarding agreement."""

import sys
from collections import Counter
from pathlib import Path

from g4_fit import safe
from g7_probe import network
from g8_fit import GATE_RATE, RATE, STEPS, explore
from g9_data import training_data
from g12_fit import MIXER_LR
from g12_model import WIDTH
from g13_rank import contrast, gradients, objective
from g14_fit import initialize
from g15_collect import OUT, ROOT, START, digest, write
from g15_data import load
from g15_model import predict, prepare, project, rerank
from joy17_rewards import check
from kg_fit import RATES, actor_files, step

# Payment column, prior strength. None disables both relation paths.
CONFIG = {
    "guide": (2, "auto"),
    "win": (0, "auto"),
    "previous": (1, "auto"),
    "weak": (2, 1.0),
    "zero": (2, None),
}
GAIN = 128.0
ALPHA = 0.4
GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
BOUND = 0.020


def direct(b, raw, weight, *, greedy=False):
    return rerank(
        raw, raw, b["mapped"], b["graph"], b["temp"][:, None], weight, greedy=greedy
    )


def calibrate(draft):
    """Use only pre-update training states and action probabilities, never outcomes."""
    curve = []
    for strength in GRID:
        stats = [Counter(), Counter()]
        for b in draft:
            raw = b["initial"]
            lp = explore(direct(b, raw, strength), b).log_softmax(1)
            old = b["old"]
            delta = (lp.exp() - old.exp()).abs().sum(1) * 0.5
            kl = (old.exp() * (old - lp)).sum(1)
            changed = direct(b, raw, strength, greedy=True).argmax(1) != raw.argmax(1)
            for i, k in enumerate(b["ids"]):
                stats[k[0][0]].update(
                    n=1, tv=float(delta[i]), kl=float(kl[i]), changed=int(changed[i])
                )
        for row in stats:
            for key in ("kl", "tv"):
                row[key] /= row["n"]
        curve.append({"weight": strength, "roles": stats})
    return max(
        r["weight"] for r in curve if all(c["kl"] <= BOUND for c in r["roles"])
    ), curve


def update(opt, params, scale, evaluate):
    import torch

    with torch.no_grad():
        before = [p.clone() for p in params]
        opt.step()
        after = [p.clone() for p in params]
        for fraction in [2.0 ** (-k) for k in range(9)] + [0.0]:
            for p, a, c in zip(params, before, after, strict=True):
                p.copy_(a.lerp(c, fraction))
            if safe(evaluate(scale + fraction)):
                return scale + fraction, fraction
    raise ValueError("failed to restore safe step")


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
                objective(z, ref, b["rank_weight"], True)
                for z, ref in ((policy, b["full_initial"]), (raw, b["initial"]))
            )
            if train:
                (ALPHA * term).backward()
            total += float(term.detach())
    return total


def audit(net, draft, route, pairs, strength):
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
            prior = direct(b, raw, strength, greedy=True)
            learned = project(z, raw, {**routed, "lambda": 0.0}, greedy=True)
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
                    versus_prior=int(f != int(prior[i].argmax())),
                    learned_only=int(v != int(learned[i].argmax())),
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
                        chosen=float(y[f, 2]),
                        without=float(y[v, 2]),
                        chosen_win=int(y[f, 0] * 4),
                        without_win=int(y[v, 0] * 4),
                    )
    if error > 2e-5 or any(row["switched_skip"] for row in counts):
        raise ValueError("graph leaked into skip decision")
    return {"roles": counts, "max_skip_error": error}


def sources():
    return {
        f: digest(Path(f))
        for f in (
            "g15_fit.py",
            "g15_collect.py",
            "g15_data.py",
            "g15_model.py",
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

    column, mode = CONFIG[key]
    enabled = mode is not None
    parts = training_data(natural, None, column)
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
    initial = step(net, parts, False, explore)
    if initial["max_log_error"] > 0.003 or not safe(initial):
        raise ValueError("sampling mismatch", initial)
    chosen, curve = calibrate(draft)
    strength = chosen if mode == "auto" else (mode or 0.0)
    for b in draft:
        b["full_initial"] = direct(b, b["initial"], strength)
    print("calibrated", key, strength, initial, flush=True)
    for j in range(STEPS + 1):
        train = j < STEPS
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), train, sampler)
        if not safe(row):
            raise ValueError(("unsafe policy step", key, j, row))
        if train:
            ref_grad = {k: gradients(p) for k, p in tracked.items()}
        row.update(
            scale=scale if enabled else 0.0,
            fraction=fraction,
            usage=audit(net, draft, route, natural[2], strength),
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
    name = key + "15"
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
        "lambda": strength,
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
            "payment": ("W", "JoyRM16", "JoyRM17")[column],
            "labels": digest(OUT / "labels" / "records.json"),
            "rm": check(),
            "initial": initial,
            "curve": curve,
            "lambda": strength,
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
