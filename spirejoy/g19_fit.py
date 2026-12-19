"""Factorial intervention on inherited draft margin growth and noisy fork rankings.

All arms reuse the same verified natural trajectories, labels, optimizer budget
and initial graph. The holdout menus are diagnostics only, never a scale target.
"""

import json
import sys
from pathlib import Path

import numpy as np

import g18_fit as base
from g18_fit import (
    GAIN,
    GATE_RATE,
    MIXER_LR,
    RATE,
    RATES,
    ROLES,
    ROOT,
    STEPS,
    WEIGHT,
    WIDTH,
    actor_files,
    digest,
    direct,
    explore,
    initialize,
    prepare,
    project,
    rank,
    safe,
    step,
    write,
)
from g18_loss import Panel, describe
from g18_loss import evaluate as scores

# per-step scale limit, reliability reweighting
ARMS = {"guide": (True, True), "scale": (True, False), "reliable": (False, True)}


def model(k):
    return "g19_" + k


def meta(k):
    path = ROOT / model(k)
    return {
        "treatment": k,
        "switches": list(ARMS[k]),
        "reference": base.meta("guide"),
        "code": {
            f: digest(Path(f)) for f in ("g19_fit.py", "g18_loss.py", "g18_origin.py")
        },
        "actors": [digest(f) for f in actor_files(path)],
        "state": digest(path / "joint.pt"),
        "config": digest(path / "relation.json"),
    }


def agreement(a, b):
    """Two paired payoff gaps. This is shrinkage, not a p-value."""
    numerator = (a + b) ** 2
    denominator = numerator + (a - b) ** 2
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )


def shrink(fork, enabled):
    """Apply the factor to the initialized weight, retaining unit total mass."""
    import torch

    labels = json.loads((base.OUT / "guide" / "labels.json").read_text())
    if (
        digest(base.OUT / "guide" / "labels.json")
        != json.loads(base.receipt("guide").read_text())["inputs"]["labels"]
    ):
        raise ValueError("fork labels changed")
    bins = {
        s: {"pairs": 0, "before": 0.0, "weighted": 0.0}
        for s in ("tie_one", "agree", "reverse")
    }
    for b in fork:
        if b["pref"] is None:
            continue
        w = b["rank_weight"]
        for i, ((h, seed), idx) in enumerate(b["ids"]):
            if not w[i].any():
                continue
            r = np.array(labels[f"{ROLES[h]}-{seed}"]["roots"][str(idx)])[:, :, 2]
            a, c = r[:, :, None] - r[:, None, :]
            n = len(a)
            x = w[i, :n, :n]
            if n != int(b["legal"][i].sum()) or not np.array_equal(
                x.numpy() > 0, r.mean(0)[:, None] > r.mean(0)[None, :]
            ):
                raise ValueError("paired ranking order mismatch")
            shrinkage = torch.as_tensor(agreement(a, c), dtype=x.dtype)
            for tag, mask in (
                ("tie_one", a * c == 0),
                ("agree", a * c > 0),
                ("reverse", a * c < 0),
            ):
                z = torch.as_tensor(mask) & (x > 0)
                bins[tag]["pairs"] += int(z.sum())
                bins[tag]["before"] += float(x[z].sum())
                bins[tag]["weighted"] += float((x * shrinkage)[z].sum())
            if enabled:
                x.mul_(shrinkage)
    mass = sum(t["weighted"] for t in bins.values())
    if not 0 < mass <= 1.00001:
        raise ValueError("invalid pair mass")
    if enabled:
        for b in fork:
            if "rank_weight" in b:
                b["rank_weight"].div_(mass)
    return {"bins": bins, "retained": mass}


def centered(z, b):
    """Equal weight per mapped logit, removing menu offsets and sampling temperature."""
    mask = b["mapped"] & b["legal"]
    x = (z * b["temp"][:, None]).masked_fill(~mask, 0).double()
    n = mask.sum(1, keepdim=True).clamp_min(1)
    return (x - x.sum(1, keepdim=True) / n).masked_fill(~mask, 0)


def slope(net, fork):
    import torch

    from loom_net import forward

    dot = norm = 0.0
    with torch.no_grad():
        for b in fork:
            y = centered(b["initial"], b)
            dot += float((centered(forward(net, b)[0], b) * y).sum())
            norm += float(y.square().sum())
    if norm <= 0 or not np.isfinite(dot):
        raise ValueError("no valid draft calibration")
    return dot / norm


def update(net, opt, params, scale, evaluate, fork, limit):
    import torch

    with torch.no_grad():
        before = [p.clone() for p in params]
        opt.step()
        after = [p.clone() for p in params]
        for fraction in [2.0 ** (-k) for k in range(9)] + [0.0]:
            for p, a, c in zip(params, before, after, strict=True):
                p.copy_(a.lerp(c, fraction))
            candidate = slope(net, fork)
            factor = 1 / candidate if limit and fraction and candidate > 1 else 1.0
            if factor != 1.0:
                net.draft_out.weight.mul_(factor)
            if safe(evaluate(scale + fraction)):
                return (
                    scale + fraction,
                    fraction,
                    {"proposal": candidate, "factor": factor},
                )
    raise ValueError("failed to restore safe step")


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
        Path(f"results/graph19-fit-{k}.json"),
        {"meta": info, "counts": stats, "steps": history},
    )
    write(folder / "summary.json", info)


def train(k, net, template, parts, stats, probe):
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
    steps = STEPS
    limit, reliable = ARMS[k]
    initialize(net, fork)
    reliability = shrink(fork, reliable)
    initial = None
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
        row["train_slope"] = slope(net, fork)
        if limit and row["train_slope"] > 1.00001:
            raise ValueError("projection failed")
        if j in (0, steps):
            values = scores(net, route, probe)
            if not j:
                initial = values[0]
            row["panel"] = describe(initial, *values, probe.support, probe.mask)
        print(k, j, row, flush=True)
        history.append(row)
        if j < steps:
            scale, row["fraction"], row["projection"] = update(
                net, opt, params, scale, evaluate, fork, limit
            )
    export(
        k, net, tensors, scale, history, {"natural": stats, "reliability": reliability}
    )


def main():
    import torch

    torch.set_num_threads(3)
    base.validated("guide")
    probe = Panel()
    data = None
    for k in sys.argv[1:] or ARMS:
        if k not in ARMS:
            raise ValueError(k)
        if (ROOT / model(k) / "summary.json").exists():
            validated(k)
            continue
        net, template = base.start("guide")
        if data is None:
            data = base.load(net, "guide")
        train(k, net, template, *data, probe)
        validated(k)


if __name__ == "__main__":
    main()
