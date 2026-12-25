"""Does the first joint update improve the fork ranking? No parameter is persisted.

Reconstruct exactly the first Adam proposal and accepted projection. Compare
the raw proposal and the ranking-only proposal under the same score cap. The
candidate steps are diagnostics, not alternative policies or valid KL steps.
"""

import json
import sys
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_fit import ALPHA, RATES, explore, rank, safe, step
from g15_model import predict, prepare, project
from g19_fit import slope
from g21_collect import BASE, digest, write
from g21_fit import readstate
from g21_gradient import linear_slope
from g21_readout import capture
from g22_fit import ranks
from g22_reward import ARMS
from g23_batches import COLUMNS, data
from g23_fit import validate
from g23_sample import OUT


def geometry(a, b):
    total = np.array([a @ a, b @ b, a @ b], dtype=float)
    x, y, dot = total
    return {
        "rank_norm": float(x**0.5),
        "ppo_norm": float(y**0.5),
        "cosine": float(dot / (x * y) ** 0.5) if x * y else None,
    }


def scale_free(w, n, g):
    """Gradient of L(w / <n,w>) with respect to the readout, keeping its input fixed."""
    s = (w * n).sum()
    if abs(float(s) - 1) > 1e-5:
        raise ValueError("expected the initial unit-slope surface")
    return (g - n * ((w * g).sum() / s)) / s


def analyze(k):
    import torch

    from loom_net import forward, groups

    cfg = validate(k)
    receipt = Path(f"results/graph23-{k}.json")
    saved = json.loads(receipt.read_text())
    path = OUT / k / (ARMS[COLUMNS[k]] + ".grad")
    if digest(path) != saved["grad"]:
        raise ValueError("wrong gradient")
    full = torch.load(path, map_location="cpu", weights_only=True)
    net = network(BASE)[0]
    state = readstate(BASE)
    natural, suffix, streams, _ = data(net, k)
    params = groups(net)

    def route(b):
        return prepare(
            net,
            b,
            state["adapter"],
            state["gate"],
            cfg["scale"],
            state["edge"],
            cfg["gain"],
            state["mixer"],
            cfg["lambda"],
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    fork, _ = ranks(net, natural, route, streams, COLUMNS[k])
    initial = rank(net, fork, route, True)
    named = dict(net.named_parameters())
    part = {
        n: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
        for n, p in named.items()
        if n in full
    }
    head = "draft_out.weight"
    if not set(full) == set(part) or head not in part:
        raise ValueError("incomplete gradient")
    out = {"receipt": digest(receipt), "initial": initial}
    for name, predicate in (
        ("draft", lambda n: n == head),
        ("shared_build", lambda n: n != head and part[n].count_nonzero().item() > 0),
    ):
        keys = sorted(n for n in part if predicate(n))

        def flat(grad, keys=keys):
            return torch.cat([grad[n].ravel() for n in keys]).double().numpy()

        a = flat(part)
        out[name] = geometry(a, flat(full) - a)
    log = saved["steps"][0]
    if log["fraction"] != 1:
        raise ValueError("first step was backtracked")

    def top():
        picks = []
        for b in fork:
            raw = forward(net, b)[0]
            adjusted = predict(net, route(b), raw, greedy=True)
            picks.extend(adjusted.argmax(1).tolist())
        return np.asarray(picks)

    with torch.no_grad():
        parent = top()

        def panel():
            for b in fork:
                raw, x = capture(net, b)
                yield {**b, "stage": "natural", "raw": raw, "base_x": x}

        w = net.draft_out.weight.double()
        n = linear_slope(panel(), w)
        probe = scale_free(w, n, full[head].double()).float()
        out["draft"].update(
            remaining_norm_ratio=float(probe.norm() / full[head].norm()),
            menus=len(parent),
        )

    def measure():
        metrics = step(net, (route(b) for b in (*natural, *suffix)), False, sampler)
        return {
            "rank": rank(net, fork, route, False),
            "slope": slope(net, fork),
            "kl": [x[1] for x in metrics["values"]],
            "kl_safe": bool(safe(metrics)),
            "changed": int((top() != parent).sum()),
        }

    for label, grad in (
        ("joint", full),
        ("rank_only", part),
        ("scale_free", {**full, head: probe}),
    ):
        net.load_state_dict(state["model"])
        opt = torch.optim.Adam(
            [{"params": p, "lr": RATES[j]} for j, p in params.items()]
        )
        opt.zero_grad(set_to_none=True)
        for n, x in grad.items():
            named[n].grad = x
        opt.step()
        with torch.no_grad():
            before = measure()
            net.draft_out.weight.mul_(1 / max(1, before["slope"]))
            after = measure()
            out[label] = {"proposal": before, "projected": after}
    actual = out["joint"]
    np.testing.assert_allclose(
        [
            initial,
            actual["proposal"]["slope"],
            actual["projected"]["rank"],
            *actual["projected"]["kl"],
        ],
        [
            log["rank"],
            log["projection"]["proposal"],
            saved["steps"][1]["rank"],
            *[x[1] for x in saved["steps"][1]["values"]],
        ],
        atol=2e-6,
        rtol=2e-6,
    )
    out["alpha"] = ALPHA
    return out


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    for arm in sys.argv[1:] or list(COLUMNS):
        result = analyze(arm)
        write(Path(f"results/graph23-step-{arm}.json"), result)
        print(arm, result, flush=True)
