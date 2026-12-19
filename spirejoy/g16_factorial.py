"""Cross the sampler and update prior while keeping fork labels and probes fixed.

Only the natural trajectories change with the sampler. Matched arms recompute
the same behavior probability, jumps retain the actual behavior denominator.
All four runs train a relation residual. No policies are deployed.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g4_fit import safe
from g7_fit import attach
from g8_data import views
from g10_edges import bind
from g15_data import payment
from g15_fit import (
    GAIN,
    GATE_RATE,
    MIXER_LR,
    RATE,
    RATES,
    START,
    STEPS,
    WIDTH,
    direct,
    explore,
    initialize,
    load,
    network,
    prepare,
    project,
    rank,
    step,
    training_data,
    update,
)
from g15_model import mapped, signal
from g15_probe import complete, contexts, fixed, inputs
from g16_aligned import FOLDER, ROLES, TRAIN, WEIGHT, digest, plan, write
from g16_collect import OUT, read
from g16_data import training
from g16_support import signed_margin
from joyrm.joy17 import Joy17RewardModel
from kg_fit import ROUTES, batches


def aligned(net):
    if json.loads((FOLDER / "plan.json").read_text()) != plan():
        raise ValueError("changed sampler")
    hashes = json.loads((FOLDER / "records.json").read_text())
    judge = Joy17RewardModel()
    pay, menus, raw = {}, {}, {}
    counts = {h: Counter() for h in ROLES}
    items = []
    for s in TRAIN:
        for h, hero in enumerate(ROLES):
            tag = f"{hero}-{s}"
            f = FOLDER / (tag + ".gz")
            b = f.with_suffix(".bin")
            if hashes[tag] != [digest(f), digest(b)]:
                raise ValueError("changed trajectory")
            (g,) = read(f)
            key = h, s
            pay[key] = payment(g, judge)
            rows, meta = views(g, hero, s, b, counts[hero])
            menus.update({(key, i): m for i, m in meta.items()})
            for route, limit in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, route, 105])
                n = len(rows[route])
                for j in rng.choice(n, min(n, limit or n), replace=False):
                    r = rows[route][j]
                    if not route:
                        raw[key, r["index"]] = r
                    counts[hero][ROUTES[route]] += 1
                    items.append(
                        {
                            "key": key,
                            "route": route,
                            "raw": r,
                            "adv": 0.0,
                            "bias": np.zeros_like(r["logits"]),
                        }
                    )
    for r in items:
        r["weight"] = 0.5 / counts[ROLES[r["key"][0]]][ROUTES[r["route"]]]
    parts = batches(net, items)
    stream = iter(sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"])))
    for j, b in enumerate(parts):
        b["ids"] = []
        for a in b["action"].tolist():
            r = next(stream)
            if b["route"] != r["route"] or a != r["raw"]["a"]:
                raise ValueError("misaligned choices")
            b["ids"].append((r["key"], r["raw"]["index"]))
        if not b["route"]:
            parts[j] = mapped(attach(b, menus), menus)
    if next(stream, None) is not None:
        raise ValueError("missing trajectory")
    bind(net, parts, raw, menus)
    for b in parts:
        route = b["route"]
        for h in range(len(ROLES)):
            scores = np.array([v[2] for (i, _), v in pay.items() if i == h])
            mean = scores.mean()
            # Same per-hero, per-route RMS normalization as g8_data.targets.
            values = [
                pay[k][2] - mean
                for t in parts
                if t["route"] == route
                for k, _ in t["ids"]
                if k[0] == h
            ]
            rms = np.sqrt(np.mean(np.square(values)))
            for i, (k, _) in enumerate(b["ids"]):
                if k[0] == h:
                    b["adv"][i] = float((pay[k][2] - mean) / rms)
    return parts


def panel():
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([x for _, x in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    parts, _ = inputs(meta, menus)
    return parts, ix, pairs, len(original), len(meta)


def inspect(net, route, probe):
    import torch

    from loom_net import forward

    parts, _ix, pairs, n, total = probe
    scores = {k: np.zeros((total, 4)) for k in ("off", "learned", "full", "support")}
    with torch.no_grad():
        for b in parts:
            raw = forward(net, b)[0]
            r = route(b)
            z = forward(net, r)[0]
            for k, v in (
                ("off", raw),
                ("learned", project(z, raw, {**r, "lambda": 0.0}, greedy=True)),
                ("full", project(z, raw, r, greedy=True)),
            ):
                scores[k][b["ids"]] = (v * b["temp"][:, None]).numpy()
            scores["support"][b["ids"]] = (
                signal(b["graph"]).masked_fill(~b["mapped"], float("nan")).numpy()
            )
    sup = scores.pop("support")
    counts = {}
    for key, z in scores.items():
        ctx = sum((signed_margin(z, sup, pairs[h]) for h in ROLES), Counter())
        a, b = z[:n].argmax(1), scores["off"][:n].argmax(1)
        d = sup[np.arange(n), a] - sup[np.arange(n), b]
        counts[key] = {
            "n": n,
            "changed": int((a != b).sum()),
            "toward": int((d > 1e-5).sum()),
            "away": int((d < -1e-5).sum()),
            "aligned": ctx["positive"],
            "eligible": ctx["eligible"],
        }
    return counts, scores["full"][:n]


def fit(parts, fork, probe, source, strength, *, export=None):
    import torch

    from loom_net import forward, groups

    net, template = network(START)
    w = torch.nn.Parameter(torch.zeros_like(template))
    gate = torch.nn.Parameter(torch.zeros(20))
    edge = torch.nn.Parameter(torch.zeros(4, 256))
    mixer = torch.nn.Parameter(torch.zeros(2, WIDTH))
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [
            {"params": [x], "lr": lr}
            for x, lr in (
                (edge, 0.002),
                (w, RATE),
                (gate, GATE_RATE),
                (mixer, MIXER_LR),
            )
        ]
    )
    params = [p for g in opt.param_groups for p in g["params"]]
    scale = 4.0
    initialize(net, fork)
    for b in fork:
        b["full_initial"] = direct(b, b["initial"], strength)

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
            strength,
        )

    def sampler(z, b):
        if "mixer" in b:
            z = project(z, forward(net, b["plain"])[0], b)
        return explore(z, b)

    def evaluate(t):
        return step(net, (route(b, t) for b in parts), False, sampler)

    hist = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        row = step(net, (route(b) for b in parts), j < STEPS, sampler)
        if not safe(row) or (
            not j and source == strength and row["max_log_error"] > 0.003
        ):
            raise ValueError(("unsafe", source, strength, row))
        row["rank"] = rank(net, fork, route, j < STEPS)
        row["panel"], scores = inspect(net, route, probe)
        hist.append(row)
        print(source, strength, j, row["panel"], flush=True)
        if j < STEPS:
            scale, row["fraction"] = update(opt, params, scale, evaluate)
    if source == 0 and strength == WEIGHT:
        np.testing.assert_allclose(
            scores, np.load(OUT / "fixed.npz")["guide"], atol=0.001, rtol=0
        )
    if export is not None:
        export(hist, net, w, gate, edge, mixer, scale)
    return hist


def main():
    import torch

    torch.set_num_threads(2)
    net = network(START)[0]
    old = training_data(training(load(net), "graph"), None, 2)
    fork = [b for b in old if not b["route"]]
    probe = panel()
    result = {}
    for source, data in ((0.0, old), (WEIGHT, aligned(net))):
        for strength in (WEIGHT, 0.0):
            result[f"{source}-{strength}"] = fit(data, fork, probe, source, strength)
    write(
        Path("results/graph16-factorial.json"),
        {
            "steps": STEPS,
            "aligned": digest(FOLDER / "records.json"),
            "ranking": digest(OUT / "graph" / "labels" / "records.json"),
            "history": result,
        },
    )


if __name__ == "__main__":
    main()
