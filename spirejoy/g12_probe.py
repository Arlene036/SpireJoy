"""Fixed choice and context tests, plus unrounded Rust / training policy parity."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_probe import network, prepare
from g9_collect import ROLES, ROOT, read, weights, write
from g10_edges import bind
from g11_eval import wait_for
from g11_probe import augment, responses
from g12_model import predict
from g12_run import ARMS, BIN, OUT, TEST, config
from kg_monitor import contexts
from kg_panel import fixed
from v9_data import decode

TESTS = [
    ("joint", "off"),
    ("joint", "bypass"),
    ("bypass", "off"),
    ("joint", "nocredit"),
    ("joint", "reversed"),
    ("double", "off"),
    ("double", "joint"),
    ("direct", "directoff"),
    ("focus", "focusoff"),
    ("prior", "prioroff"),
    ("joint", "win"),
    ("joint", "focus"),
    ("focus", "direct"),
    ("direct", "prior"),
    ("off", "focusoff"),
    ("off", "directoff"),
    ("directoff", "prioroff"),
]


def inputs(meta, menus):
    pair = prepare(meta, menus, False)
    bind(network(ARMS["prior"])[0], pair[0], [x for x, _ in meta], menus)
    return pair


def choices(pair, k, modes):
    import torch

    actor = ARMS[k]
    net, w = network(actor)
    r = config(k)
    data = torch.load(ROOT / actor / "joint.pt", map_location="cpu", weights_only=True)
    edge, gate = data["edge"], data["gate"]
    mixer = data.get("mixer") if "mixer" in r else None
    for key, t in [("edge", edge), ("gate", gate), ("projection", w), ("mixer", mixer)]:
        if t is not None and t.tolist() != r[key]:
            raise ValueError(("stale parameters", k, key))
    output = {}
    for m in modes:
        factor = {"double": 2.0, "off": 0.0}.get(m, 1.0)
        head = mixer
        if m == "bypass":
            head = None
        if m == "nocredit":
            head = mixer.clone()
            head[1].zero_()
        output[m] = predict(
            pair,
            net,
            w,
            gate,
            r["scale"] * factor,
            edge,
            r["gain"] * factor,
            head,
            reverse=m == "reversed",
        )
    return output


def all_scores(meta, menus):
    pair = inputs(meta, menus)
    pred = {}
    for k in ["prior", "binary", "direct", "focus", "joint", "win"]:
        modes = ["full", "off"]
        if k == "joint":
            modes += ["reversed", "bypass", "nocredit", "double"]
        for mode, raw in choices(pair, k, modes).items():
            key = k if mode == "full" else k + "off" if k != "joint" else mode
            pred[key] = np.stack(raw)
    return pred


def effect(before, after, pairs):
    """Compare contextual logit margins with the same two hands under both interventions."""
    i, j, a, b = np.asarray(pairs).T

    def margins(z):
        return z[i, a] - z[i, b] - z[j, a] + z[j, b]

    old, new = margins(before), margins(after)
    delta = new - old
    return {
        "n": len(delta),
        "increase": int((delta > 1e-4).sum()),
        "decrease": int((delta < -1e-4).sum()),
        "to_positive": int(((old <= 0) & (new > 0)).sum()),
        "to_nonpositive": int(((old > 0) & (new <= 0)).sum()),
        "median": float(np.median(delta)),
        "average": float(delta.mean()),
    }


def panel():
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([x for _, x in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    opposite = augment(original, ix, meta, menus)
    pred = all_scores(meta, menus)
    n = len(original)
    with np.load(OUT.parent / "g11" / "fixed.npz") as previous:
        for k, old in [("prior", "joy"), ("prioroff", "off"), ("binary", "win")]:
            np.testing.assert_allclose(
                pred[k][:n], previous[old], atol=1e-4, rtol=1.0e-5
            )
    result = {}
    raw = np.stack([x for _, x in meta])
    for h in ROLES:
        moves = {
            a + "-" + b: movement(pred[b][ix[h]], pred[a][ix[h]], raw[ix[h]])
            for a, b in TESTS
        }
        context = {
            k: {"gap": conditional(z, pairs[h]), "opposite": responses(z, opposite[h])}
            for k, z in pred.items()
        }
        shifts = {a + "-" + b: effect(pred[b], pred[a], pairs[h]) for a, b in TESTS}
        result[h] = {"moves": moves, "context": context, "shifts": shifts}
        print(h, {k: v["changed"] for k, v in moves.items()}, flush=True)
    np.savez_compressed(OUT / "fixed.npz", **{k: v[:n] for k, v in pred.items()})
    write(Path("results/graph12-probe.json"), result)


def verify(k, h):
    path = OUT / k
    seed = TEST[0]
    wait_for(path / f"{h}-{seed}.gz")
    (ref,) = read(path / f"{h}-{seed}.gz")
    a, b, d = weights(ARMS[k])
    dst = path / f"{h}-{seed}.bin"
    g = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(seed), "panel", dst, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
        )
    )
    meta, menus = [], []
    for x, p, live, rel in zip(
        decode(dst), ref["picks"], g["picks"], ref["kg"], strict=True
    ):
        if live[:4] != p[:4] or x["a"] != p[3]:
            raise ValueError("divergent prefix")
        meta.append((x, np.zeros_like(x["logits"])))
        menus.append((rel[1], p[2], p[0]))
    pred = choices(inputs(meta, menus), k, ["off", "full"])
    metrics = {}
    for name, col in [("off", 3), ("full", 5)]:
        err = max(
            float(abs(v - np.asarray(row[col])).max())
            for v, row in zip(pred[name], ref["kg"], strict=True)
        )
        if err > 0.003:
            raise ValueError((k, h, name, err))
        metrics[name] = err
    if any(v.argmax() != p[3] for v, p in zip(pred["full"], ref["picks"], strict=True)):
        raise ValueError("different choice")
    return {"n": len(meta), **metrics}


def main():
    import torch

    torch.set_num_threads(2)
    if "--verify" in sys.argv:
        report = {}
        for k in ARMS:
            report[k] = {h: verify(k, h) for h in ROLES}
            print(k, report[k], flush=True)
        write(Path("results/graph12-parity.json"), report)
    else:
        panel()


if __name__ == "__main__":
    main()
