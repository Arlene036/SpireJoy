"""Paired menu probes. Compare inferred policy, wrong wiring and module-off."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from g4_probe import movement, response
from g6_probe import complete, conditional
from g7_fit import attach, augment
from g7_run import ARMS, BIN, OUT, ROLES, ROOT, STARTS, model, read, weights, write
from kg_fit import batches, parent
from kg_monitor import contexts
from kg_panel import fixed
from v9_data import decode

DEST = Path("results/graph7-probe.json")


def network(label):
    import torch

    net = parent()
    state = torch.load(ROOT / label / "joint.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"])
    return net, state.get("adapter")


def prepare(meta, menus, rot):
    data = [
        {"raw": r, "bias": np.zeros_like(k), "weight": 0.0, "adv": 0.0, "route": 0}
        for r, k in meta
    ]
    parts = batches(parent(), data)
    ix = np.argsort([r["n_tok"] for r, _ in meta], kind="stable")
    pos = 0
    for i, b in enumerate(parts):
        n = len(b["legal"])
        b["ids"] = ix[pos : pos + n]
        parts[i] = attach(b, menus, rot)
        pos += n
    if pos != len(meta):
        raise ValueError("unaligned")
    return parts, ix


def scores(pair, net, w=None, scale=0.0, *, adapt=augment):
    import torch

    from loom_net import forward

    parts, ix = pair
    out = [None] * len(ix)
    with torch.no_grad():
        for b in parts:
            z = forward(net, adapt(b, w, scale) if scale else b)[0] * 1.5
            for i, y, n in zip(b["ids"], z, b["legal"].sum(1), strict=True):
                out[i] = y[: int(n)].numpy()
    return out


def check_live(key, h, *, runtime=None, adapt=augment, bind=None):
    if runtime is None:
        folder, s, engine, label, r = OUT, STARTS[0], BIN, ARMS[key], model(key)
    else:
        folder, s, engine, label, r = runtime
    name = folder / key / f"{h}-{s}.gz"
    ref = read(name)[0]
    a, b, d = weights(label)
    binary = name.with_suffix(".bin")
    g = json.loads(
        subprocess.check_output(
            [engine, a, b, h, str(s), "panel", binary, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(folder / key / "relation.json")),
        )
    )
    meta, menus = [], []
    for x, p, live, rel in zip(
        decode(binary), ref["picks"], g["picks"], ref["kg"], strict=True
    ):
        if live[:4] != p[:4] or x["a"] != p[3]:
            raise ValueError("drift")
        meta.append((x, np.zeros_like(x["logits"])))
        menus.append((rel[1], p[2], p[0]))
    net, w = network(label)
    pair = prepare(meta, menus, r["rotate"])
    if bind is not None:
        bind(net, pair[0], [x for x, _ in meta], menus)
    err = []
    for scale, j in [(0, 3), (r["scale"], 5)]:
        z = scores(pair, net, w, scale, adapt=adapt)
        err.append(
            max(
                float(abs(v - np.asarray(row[j])).max())
                for v, row in zip(z, ref["kg"], strict=True)
            )
        )
    if max(err) > 0.003:
        raise ValueError((h, key, err))
    return {"menus": len(meta), "max_abs": err}


def run():
    import torch

    torch.set_num_threads(3)
    meta, ix, pairs = contexts()
    rows = list(fixed())
    k = np.stack([x for _, x in meta])
    all_rows = complete(rows, ix, pairs, k)
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(all_rows, meta, strict=True)
    ]
    prepared = [prepare(meta, menus, rot) for rot in [False, True]]
    pred = {}
    for name, label in {
        "w": "edgewin",
        "plain": "edgeplain",
        "internal": "rel6strong",
        **ARMS,
        "unit": "embed7",
        "noise_off": "noise7",
    }.items():
        net, w = network(label)
        m = (
            model("active" if name == "unit" else name)
            if name in ARMS or name == "unit"
            else {"scale": 0.0, "rotate": False}
        )
        if name == "unit":
            m["scale"] = 1.0
        if w is not None and m["scale"] and w.tolist() != m["projection"]:
            raise ValueError("wrong projection")
        pred[name] = np.stack(scores(prepared[int(m["rotate"])], net, w, m["scale"]))
    np.savez_compressed(
        OUT / "fixed.npz", **{name: x[: len(rows)] for name, x in pred.items()}
    )
    out = {}
    for h, idx in ix.items():
        cell = out[h] = {}
        for name, z in pred.items():
            cell[name] = {
                "context": conditional(z, pairs[h]),
                "relative": response(z - pred["plain"], k, pairs[h]),
                "off": movement(pred["bare"][idx], z[idx], k[idx]),
                "plain": movement(pred["plain"][idx], z[idx], k[idx]),
            }
        print(h, cell["active"], flush=True)
    verify = {h: check_live("active", h) for h in ROLES}
    print(verify)
    write(DEST, {"roles": out, "verified": verify})


if __name__ == "__main__":
    run()
