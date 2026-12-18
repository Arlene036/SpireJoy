"""Fixed choice and context tests, plus unrounded Rust / training policy parity."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_probe import network
from g9_collect import ROLES, ROOT, read, weights, write
from g11_eval import wait_for
from g11_probe import augment, responses
from g12_probe import effect, inputs
from g13_probe import scrambled
from g14_model import predict, prepare
from g14_run import ARMS, BIN, OUT, PAIRS, TEST, config
from kg_monitor import contexts
from kg_panel import fixed
from v9_data import decode

TESTS = PAIRS + [
    ("split", "reversed"),
    ("split", "left"),
    ("split", "right"),
    ("strong", "sreverse"),
    ("strong", "sleft"),
    ("strong", "sright"),
    ("up", "uleft"),
    ("up", "uright"),
    ("eight", "off"),
    ("flat", "flatOff"),
    ("win", "winOff"),
]


def choices(pair, k, modes, *, relation=None):
    import torch

    from loom_net import forward

    actor = ARMS[k]
    net, w = network(actor)
    r = config(k) if relation is None else relation
    state = torch.load(ROOT / actor / "joint.pt", map_location="cpu", weights_only=True)
    for attr in ("gate", "edge", "mixer"):
        if state[attr].tolist() != r[attr]:
            raise ValueError(("stale", k, attr))
    if w.tolist() != r["projection"]:
        raise ValueError(("stale", k))
    output = {}
    with torch.no_grad():
        for m in modes:
            parts, ix = (
                scrambled(pair, 1 if m == "left" else -1)
                if m in ("left", "right")
                else pair
            )
            rows = [None] * len(ix)
            for b in parts:
                raw = forward(net, b)[0]
                batch = prepare(
                    net,
                    b,
                    w,
                    state["gate"],
                    0.0 if m == "off" else r["scale"],
                    state["edge"],
                    r["gain"],
                    state["mixer"],
                    8.0 if m == "eight" else r.get("conditional"),
                    reverse=m == "reverse",
                )
                y = predict(net, batch, raw, greedy=True) * b["temp"][:, None]
                for j, t, n in zip(b["ids"], y, b["legal"].sum(1), strict=True):
                    rows[j] = t[: int(n)].numpy()
            output[m] = rows
    return output


def all_scores(meta, menus, *, controls):
    pair = inputs(meta, menus)
    result = {}
    for k in ARMS:
        if k in ("soff", "off"):
            continue
        modes = {"full": k}
        if k == "split":
            modes["off"] = "off"
            if controls:
                modes.update(
                    left="left", right="right", reverse="reversed", eight="eight"
                )
        if k == "strong":
            modes["off"] = "soff"
            if controls:
                modes.update(left="sleft", right="sright", reverse="sreverse")
        if controls and k in ("flat", "win"):
            modes["off"] = k + "Off"
        if controls and k == "up":
            modes.update(left="uleft", right="uright")
        for m, rows in choices(pair, k, modes).items():
            result[modes[m]] = np.stack(rows)
    return result


def panel():
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([x for _, x in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    opposite = augment(original, ix, meta, menus)
    pred = all_scores(meta, menus, controls=True)
    n = len(original)
    with np.load(OUT.parent / "g13" / "fixed.npz") as previous:
        np.testing.assert_allclose(
            pred["parent"][:n], previous["paired"], atol=1e-4, rtol=1e-5
        )
    for a, b in [("split", "off"), ("strong", "soff"), ("up", "off"), ("eight", "off")]:
        assert np.array_equal(pred[a].argmax(1) == 3, pred[b].argmax(1) == 3)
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
    write(Path("results/graph14-probe.json"), result)


def verify(k, h, *, relation=None):
    path = OUT / k
    seed = TEST[0]
    wait_for(path / f"{h}-{seed}.gz")
    (ref,) = read(path / f"{h}-{seed}.gz")
    a, b, d = weights(ARMS[k])
    dst = path / f"{h}-{seed}.bin"
    g = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(seed), "panel", dst, "--draft", d],
            env=dict(
                os.environ,
                VECLIB_MAXIMUM_THREADS="1",
                SPIRE_RELATION=str(path / "relation.json"),
            ),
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
    pred = choices(inputs(meta, menus), k, ["off", "full"], relation=relation)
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


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    if "--verify" in sys.argv:
        write(
            Path("results/graph14-parity.json"),
            {k: {h: verify(k, h) for h in ROLES} for k in ARMS},
        )
    else:
        panel()
