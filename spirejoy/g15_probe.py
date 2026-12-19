"""Fixed choice and context tests, plus unrounded Rust / training policy parity."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_fit import features
from g7_probe import network
from g9_collect import ROLES, ROOT, read, weights, write
from g11_eval import wait_for
from g11_probe import augment, responses
from g12_probe import effect
from g12_probe import inputs as setup
from g13_probe import scrambled
from g15_model import mapped, predict, prepare
from g15_run import ARMS, BIN, OUT, PAIRS, TEST, config
from kg_monitor import contexts
from kg_panel import fixed
from v9_data import decode

TESTS = PAIRS + [
    ("guide", "reversed"),
    ("guide", "chronology"),
    ("guide", "left"),
    ("guide", "right"),
    ("single", "off"),
    ("weak", "weakOff"),
    ("win", "winOff"),
    ("guide", "single"),
]


def inputs(meta, menus):
    parts, ix = setup(meta, menus)
    import torch

    result = []
    for b in parts:
        alt = b["graph"].clone()
        for i, k in enumerate(b["ids"]):
            deck, offers, act = menus[k]
            v = torch.as_tensor(features(deck[::-1], offers, act))
            n = len(offers)
            alt[i, :n, 2] = v[:, 2]
            torch.testing.assert_close(alt[i, :n], v)
        result.append({**mapped(b, menus), "reverse_order": alt})
    return result, ix


def choices(pair, k, modes, *, relation=None, actors=ARMS):
    import torch

    from loom_net import forward

    actor = actors[k]
    net, w = network(actor)
    r = config(k) if relation is None else relation
    state = torch.load(ROOT / actor / "joint.pt", map_location="cpu", weights_only=True)
    if k == "prior":
        w = torch.zeros_like(w)
        state = {f: torch.zeros_like(state[f]) for f in ("gate", "edge", "mixer")}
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
                if m == "chronology":
                    b = {**b, "graph": b["reverse_order"]}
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
                    1.0 if m == "single" else r["lambda"],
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
        modes = {"full": k}
        if controls and k == "guide":
            modes.update(
                left="left",
                right="right",
                reverse="reversed",
                chronology="chronology",
                single="single",
            )
        if controls and k in ("weak", "win"):
            modes["off"] = k + "Off"
        for m, rows in choices(pair, k, modes).items():
            result[modes[m]] = np.stack(rows)
    return result


def panel(
    *,
    score=all_scores,
    tests=TESTS,
    folder=OUT,
    edition=15,
    extra_audit=None,
    controls=(("guide", "off"), ("prior", "off"), ("learned", "off")),
):
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([x for _, x in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    opposite = augment(original, ix, meta, menus)
    pred = score(meta, menus, controls=True)
    if extra_audit is not None:
        extra_audit(menus, pred, ix, pairs, tests)
    n = len(original)
    for a, b in controls:
        assert np.array_equal(pred[a].argmax(1) == 3, pred[b].argmax(1) == 3)
    result = {}
    raw = np.stack([x for _, x in meta])
    for h in ROLES:
        moves = {
            a + "-" + b: movement(pred[b][ix[h]], pred[a][ix[h]], raw[ix[h]])
            for a, b in tests
        }
        context = {
            k: {"gap": conditional(z, pairs[h]), "opposite": responses(z, opposite[h])}
            for k, z in pred.items()
        }
        shifts = {a + "-" + b: effect(pred[b], pred[a], pairs[h]) for a, b in tests}
        result[h] = {"moves": moves, "context": context, "shifts": shifts}
        print(h, {k: v["changed"] for k, v in moves.items()}, flush=True)
    np.savez_compressed(folder / "fixed.npz", **{k: v[:n] for k, v in pred.items()})
    write(Path(f"results/graph{edition}-probe.json"), result)


def verify(k, h, *, relation=None, actors=ARMS, folder=OUT, seed=TEST[0]):
    path = folder / k
    wait_for(path / f"{h}-{seed}.gz")
    (ref,) = read(path / f"{h}-{seed}.gz")
    a, b, d = weights(actors[k])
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
    pred = choices(
        inputs(meta, menus), k, ["off", "full"], relation=relation, actors=actors
    )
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
            Path("results/graph15-parity.json"),
            {k: {h: verify(k, h) for h in ROLES} for k in ARMS},
        )
    else:
        from g7_view import page

        panel()
        page(OUT, "knowledge/compare15.html", extra=False)
