"""Attribution experiment on the same four Adam steps. Does the policy resist the graph?

Replay the saved fit first. Remove one source of gradients at a time, leaving
the rollout, full validation KL, reference logits and optimizer unchanged.
All interventions are local to this offline process. No weight files are saved.
"""

import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g18_fit as fit
from g15_model import signal
from g18_collect import OUT, write
from g18_origin import components, contrast, report


def describe(parent, after, learned, full, u, mask):
    stats = []
    changes = {"higher": [], "equal": [], "lower": []}
    for a, b, z, y, x, m in zip(parent, after, learned, full, u, mask, strict=True):
        _, pair = contrast(a, m, x)
        if pair:
            stats.append(components(a, b, z, y, x, m, pair))
        i = int(a.argmax())
        if not m[i]:
            continue
        for j in np.flatnonzero(m):
            if i == j:
                continue
            diff = x[j] - x[i]
            tag = "higher" if diff > 1e-7 else "lower" if diff < -1e-7 else "equal"
            changes[tag].append([a[i] - a[j], b[i] - b[j]])
    # Fit a single positive scale on *controls* only. It cannot change a ranking.
    controls = changes["equal"] + changes["lower"]
    v, w = np.asarray(controls).T
    scale = float(v @ w / (v @ v))
    rows = {}
    for tag, pairs in changes.items():
        if not pairs:
            continue
        a, b = np.asarray(pairs).T
        rows[tag] = {
            "n": len(a),
            "wider": int(sum(b > a)),
            "before": float(a.mean()),
            "after": float(b.mean()),
            "shift": float((b - a).mean()),
            "residual": float((b - scale * a).mean()),
            "rmse": float(np.mean((b - scale * a) ** 2) ** 0.5),
        }
    return {
        "condition": report(stats),
        "control_scale": scale,
        "contrasts": rows,
        "changed": int(sum(after.argmax(1) != full.argmax(1))),
    }


def evaluate(net, route, panel):
    import torch

    from loom_net import forward

    scores = [np.zeros((len(panel), 4)) for _ in range(3)]
    with torch.no_grad():
        for b in panel.parts:
            raw = forward(net, b)[0]
            r = route(b)
            z = forward(net, r)[0]
            for a, x in zip(
                scores,
                (
                    raw,
                    fit.project(z, raw, {**r, "lambda": 0.0}, greedy=True),
                    fit.project(z, raw, r, greedy=True),
                ),
                strict=True,
            ):
                a[b["ids"]] = (x * b["temp"][:, None]).numpy()
    return scores


class Panel:
    def __init__(self):
        from g15_probe import inputs
        from kg_panel import fixed

        rows = list(fixed())
        menus = [(deck, r["opts"], r["act"]) for _, _, _, r, deck, _ in rows]
        self.parts = inputs([(r, k) for _, _, _, r, _, k in rows], menus)[0]
        self.mask = np.zeros((len(rows), 4), dtype=bool)
        self.support = np.zeros((len(rows), 4))
        for b in self.parts:
            self.mask[b["ids"]] = b["mapped"].numpy()
            self.support[b["ids"]] = signal(b["graph"].double().numpy())

    def __len__(self):
        return len(self.mask)


def run(mode, parts, stats, panel):
    net, template = fit.start("guide")
    step, rank, init = fit.step, fit.rank, fit.initialize
    samples = []

    def track(net, route, panel):
        if len(samples) in (0, fit.STEPS):
            samples.append(evaluate(net, route, panel))
        else:
            samples.append(None)
        return (None,)

    def training_step(net, data, train, sampler):
        return step(net, data, train and mode != "rank_only", sampler)

    def ranking(net, fork, route, train):
        if mode == "ppo_only":
            return None
        return rank(net, fork, route, train)

    def initialize(net, draft):
        init(net, draft)
        if mode == "uniform":
            mass = sum(float(b["pref"].sum()) for b in draft if b["pref"] is not None)
            for b in draft:
                if b["pref"] is not None:
                    b["rank_weight"] = b["pref"] / mass

    with patch.multiple(
        fit, inspect=track, step=training_step, rank=ranking, initialize=initialize
    ):
        log = fit.train("guide", net, template, parts, stats, panel, save=False)
    initial = samples[0][0]
    if mode == "joint":
        np.savez_compressed(OUT / "loss-reference.npz", parent=initial)
        with np.load(OUT / "fixed.npz") as saved:
            for name, v in zip(["off", "learned", "guide"], samples[-1], strict=True):
                np.testing.assert_allclose(v, saved[name], atol=1e-4, rtol=0)
    with np.load(OUT / "loss-reference.npz") as r:
        np.testing.assert_array_equal(initial, r["parent"])
    result = describe(initial, *samples[-1], panel.support, panel.mask)
    result["fraction"] = [x["fraction"] for x in log[:-1]]
    result["draft_kl"] = log[-1]["values"][0][1]
    result["start_error"] = log[0]["max_log_error"]
    return result


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    start = time.monotonic()
    panel = Panel()
    parts, stats = fit.load(fit.start("guide")[0], "guide")
    results = {}
    print("loaded", time.monotonic() - start, flush=True)
    for name in ("joint", "ppo_only", "rank_only", "uniform"):
        results[name] = run(name, parts, stats, panel)
        print(name, time.monotonic() - start, json.dumps(results[name]), flush=True)
        write(OUT / f"loss-{name}.json", results[name])
    write(Path("results/graph18-loss.json"), results)
