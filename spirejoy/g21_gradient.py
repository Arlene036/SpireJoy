"""Separate PPO and fork gradients from the shared draft projection.

This is a frozen-feature diagnostic. Only the final linear readout is changed.
No outcome from either evaluation panel is used to fit any parameter.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g8_fit import explore
from g13_rank import objective
from g15_fit import ALPHA, RATES, STEPS
from g19_fit import centered
from g21_collect import BASE, ROLES, digest, write
from g21_credit import geometry
from g21_fit import readstate
from g21_panels import load_panel
from g21_readout import CACHE, LABELS, load, readout
from kg_fit import LIMIT, MASS, PENALTY

CONDITIONS = {
    "scale": ("scale", RATES["draft"]),
    "normal": ("normal", RATES["draft"]),
    "slow": ("scale", RATES["build"]),
    "uncapped": ("none", RATES["draft"]),
}


def matched(a, b):
    import torch

    for x, y in zip(a, b, strict=True):
        if (set(x) ^ set(y)) - {"rank_weight"}:
            raise ValueError("batch fields")
        for k in x.keys() - {"rank_weight", "adv"}:
            if isinstance(x[k], torch.Tensor):
                torch.testing.assert_close(x[k], y[k], rtol=0, atol=0)
            elif x[k] != y[k]:
                raise ValueError(k)


def linear_slope(data, initial):
    """Exact regression slope is s dot w for a frozen body."""
    import torch

    s = torch.zeros_like(initial, dtype=torch.double)
    den = 0.0
    for b in data:
        if b["stage"] == "natural":
            y = centered(b["raw"], b)
            s += (y[..., None] * b["base_x"].double()).sum((0, 1))
            den += float(y.square().sum())
    if den <= 0:
        raise ValueError("insufficient reference spread")
    s = s / den
    if abs(float((s * initial).sum()) - 1) > 1e-5:
        raise ValueError("slope mismatch")
    return s


def constrain(weight, normal, mode):
    slope = float((normal * weight).sum())
    if mode not in ("none", "scale", "normal"):
        raise ValueError(mode)
    if slope <= 1 or mode == "none":
        return weight
    if mode == "scale":
        return weight / slope
    return (weight - normal * ((slope - 1) / float((normal * normal).sum()))).float()


def terms(data, weight):
    """Same actor and pair losses as the joint update, restricted to draft."""
    from loom_net import clipped

    losses = defaultdict(float)
    for b in data:
        raw, z = readout(b, weight)
        p = explore(z, b).log_softmax(1)
        gain = clipped(p, b["old"], b["action"], b["adv"])
        kl = (b["old"].exp() * (b["old"] - p)).sum(1)
        losses[b["stage"]] += MASS[0] * ((PENALTY[0] * kl - gain) @ b["weight"])
        if "rank_weight" in b:
            for k, v in (("full", z), ("raw", raw)):
                losses[k] += 0.5 * ALPHA * objective(v, b[k], b["rank_weight"], True)
    return losses


def gradients(data, initial):
    import torch

    w = initial.clone().requires_grad_(True)
    losses = terms(data, w)
    g = {k: torch.autograd.grad(v, w, retain_graph=True)[0] for k, v in losses.items()}
    g["ppo"] = g["natural"] + g["suffix"]
    g["rank"] = g["full"] + g["raw"]
    g["total"] = g["ppo"] + g["rank"]
    torch.testing.assert_close(
        g["total"],
        torch.autograd.grad(sum(losses.values()), w)[0],
        rtol=1e-4,
        atol=1e-5,
    )
    return g


def divergence(data, w):
    kl = 0.0
    for b in data:
        old = b["old"]
        p = explore(readout(b, w)[1], b).log_softmax(1)
        kl += float((old.exp() * (old - p)).sum(1) @ b["weight"])
    if not np.isfinite(kl):
        raise ValueError("invalid KL")
    return kl


def optimize(data, initial, normal, mode, lr):
    import torch

    w = initial.clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    rows = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        sum(terms(data, w).values()).backward()
        with torch.no_grad():
            start = w.clone()
            opt.step()
            candidate = w.clone()
            for f in [2.0**-j for j in range(9)] + [0.0]:
                proposal = start.lerp(candidate, f)
                w.copy_(constrain(proposal, normal, mode) if f else start)
                kl = divergence(data, w)
                if kl <= LIMIT["draft"]:
                    break
            else:
                raise ValueError("no safe fraction")
            slope = float((normal * w).sum())
            if mode != "none" and slope > 1.00001:
                raise ValueError("invalid projection")
            rows.append(
                {
                    "fraction": f,
                    "proposal": float((normal * proposal).sum()),
                    "slope": slope,
                    "kl": kl,
                }
            )
    return w.detach(), rows


def actual(initial):
    delta, updates, shrink = [], [], []
    for k in LABELS:
        fit = json.loads(Path(f"results/graph21-{k}.json").read_text())
        factors = [r["projection"]["factor"] for r in fit["steps"][:-1]]
        if len(factors) != STEPS:
            raise ValueError("missing projection record")
        w = readstate("g21_" + k)["model"]["draft_out.weight"].double()
        factor = float(np.prod(factors))
        shrink.append((factor - 1) * initial.double())
        delta.append(w - initial.double())
        updates.append(w - factor * initial.double())
    return {
        "net": geometry(*delta),
        "surviving_increments": geometry(*updates),
        "common_scaling": geometry(*shrink),
        "retained": [
            1.0 + float((s * initial).sum() / (initial.double() ** 2).sum())
            for s in shrink
        ],
    }


def interval(panel, values):
    """Hero-specific paired seed bootstrap. Each seed gets equal weight."""
    result = {}
    if len(values) != len(panel["groups"]):
        raise ValueError("panel size")
    for role in ROLES:
        grouped = defaultdict(list)
        for (h, s), v in zip(panel["groups"], values, strict=True):
            if h == role:
                grouped[s].append(v)
        x = np.stack([np.mean(v, axis=0) for v in grouped.values()])
        idx = np.random.default_rng(2183).integers(len(x), size=(5000, len(x)))
        result[role] = {
            "seeds": len(x),
            "mean": x.mean(0).tolist(),
            "ci95": np.quantile(x[idx].mean(1), [0.025, 0.975], axis=0).tolist(),
        }
    return result


def predictions(panel, w):
    """Compare greedy deployment on the fixed panel and sampling on held forks."""
    n = len(panel["groups"])
    choices = np.full(n, -1)
    plain = np.full(n, -1)
    held = "outcomes" in panel
    expected = np.zeros((n, 2))
    for b in panel["values"]:
        raw, z = readout(b, w, greedy=not held)
        ix = b["indices"]
        if np.any(choices[ix] != -1):
            raise ValueError("reused menu")
        choices[ix] = z.argmax(1).numpy()
        plain[ix] = raw.argmax(1).numpy()
        if held:
            p = explore(z, {**b, "route": 0}).exp().double()
            for i, j in enumerate(ix):
                y = panel["outcomes"][j].double().mean(0)
                if (
                    y.shape != (int(b["legal"][i].sum()), 2)
                    or not b["legal"][i, : len(y)].all()
                ):
                    raise ValueError("action order")
                expected[j] = (p[i, : len(y)] @ y).numpy()
    if min(choices) < 0:
        raise ValueError("missing menu")
    return choices, plain, expected


def measure(panels, initial, variants):
    fixed, hold = panels
    ref, base_off, _ = predictions(fixed, initial)
    base = predictions(hold, initial)[2]
    result = {
        "fixed": len(ref),
        "hold": len(base),
        "initial_graph_flips": int((ref != base_off).sum()),
        "arms": {},
    }
    for mode, models in variants.items():
        rows = {}
        choices = []
        payoff = []
        for k, w in models.items():
            top, off, _ = predictions(fixed, w)
            y = predictions(hold, w)[2]
            rows[k] = {
                "changed": int((top != ref).sum()),
                "changed_off": int((off != base_off).sum()),
                "graph_flips": int((top != off).sum()),
                "vs_initial": interval(hold, y - base),
            }
            choices.append(top)
            payoff.append(y)
        rows["difference"] = int((choices[1] != choices[0]).sum())
        rows["joy_minus_win"] = interval(hold, payoff[1] - payoff[0])
        result["arms"][mode] = rows
    return result


def main():
    import torch

    torch.set_num_threads(1)
    data = {k: load(k) for k in LABELS}
    matched(*data.values())
    initial = readstate(BASE)["model"]["draft_out.weight"].detach()
    normal = linear_slope(data["w1"], initial)
    gradients_by_arm = [gradients(v, initial) for v in data.values()]
    pairs = {
        k: geometry(*(g[k] for g in gradients_by_arm)) for k in gradients_by_arm[0]
    }
    audit = {
        "actual_update": actual(initial),
        "origin": pairs,
        "normal_vs_descent": {
            k: geometry(normal, -g["total"])["cosine"]
            for k, g in zip(data, gradients_by_arm, strict=True)
        },
        "traces": {},
    }
    print("cosines", {k: round(v["cosine"], 5) for k, v in pairs.items()}, flush=True)
    variants = {}
    for name, (mode, lr) in CONDITIONS.items():
        traces = {"cap": mode, "lr": lr}
        models = {}
        for k, samples in data.items():
            models[k], traces[k] = optimize(samples, initial, normal, mode, lr)
        traces["net"] = geometry(*(v - initial for v in models.values()))
        audit["traces"][name] = traces
        variants[name] = models
        print(name, traces["net"]["cosine"], flush=True)
    # Materialize all variants before accessing the test panels.
    with torch.no_grad():
        audit["panels"] = measure(
            [load_panel(k) for k in ("fixed", "hold")], initial, variants
        )
    audit["inputs"] = {
        k: digest(CACHE / f"{k}.json") for k in (*LABELS, "fixed", "hold")
    }
    write(Path("results/graph21-gradients.json"), audit)
    for k, v in audit["panels"]["arms"].items():
        print(k, v["w1"]["changed"], v["first"]["changed"], v["difference"])


if __name__ == "__main__":
    main()
