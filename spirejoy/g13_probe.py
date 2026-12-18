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
from g12_model import predict
from g12_probe import effect, inputs
from g13_matched import KEY, matched
from g13_run import ARMS, BIN, OUT, PAIRS, TEST, config
from kg_monitor import contexts
from kg_panel import fixed
from v9_data import decode

TESTS = PAIRS + [
    ("amp", KEY),
    ("paired", "reversed"),
    ("amp", "areverse"),
    ("off", "aoff"),
    ("paired", "left"),
    ("paired", "right"),
    ("amp", "aleft"),
    ("amp", "aright"),
    ("paired", "double"),
    ("paired", "bypass"),
]


def scrambled(pair, direction):
    """Assign the same graph evidence to the wrong cards. Leave skip, tokens and order untouched."""
    import torch

    batches, ids = pair
    if direction not in (-1, 1):
        raise ValueError("expected one of two cyclic permutations")
    result = []
    for b in batches:
        if not (
            b["legal"].all()
            and b["legal"].shape[1] == 4
            and (b["kind"][:, :3] == 17).all()
            and (b["kind"][:, 3] == 18).all()
        ):
            raise ValueError("only three cards plus a skip can be permuted")
        perm = torch.tensor([(i + direction) % 3 for i in range(3)] + [3])
        result.append(
            {
                **b,
                "graph": b["graph"][:, perm],
                "neighbors": b["neighbors"][:, :, perm],
                "adjacent": b["adjacent"][:, :, perm],
            }
        )
    return result, ids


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
            scrambled(pair, 1 if m == "left" else -1)
            if m in ("left", "right")
            else pair,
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


def all_scores(meta, menus, *, controls=False):
    pair = inputs(meta, menus)
    pred = {}
    for k in ["paired", "amp", "heavy", "boost", "binary", "bwin", "up", KEY]:
        modes = {"full": k}
        if k in ("paired", "amp", "boost"):
            modes["off"] = {"paired": "off", "boost": "boff", "amp": "aoff"}[k]
        if controls and k in ("paired", "amp"):
            modes.update(
                dict(
                    zip(
                        ("reversed", "left", "right"),
                        ("reversed", "left", "right")
                        if k == "paired"
                        else ("areverse", "aleft", "aright"),
                        strict=True,
                    )
                )
            )
            if k == "paired":
                modes.update(bypass="bypass", double="double")
        for mode, raw in choices(pair, k, modes).items():
            pred[modes[mode]] = np.stack(raw)
    return pred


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
    with np.load(OUT.parent / "g12" / "extra.npz") as previous:
        for k, old in [("boost", "boost"), ("boff", "boostoff"), ("bwin", "bwin")]:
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
    write(Path("results/graph13-probe.json"), result)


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


def branches():
    from collections import Counter

    from g11_support import validate as contrast
    from g12_support import gain, records

    hashes = {}
    data = list(records(hashes))
    if hashes != json.loads(Path("results/graph12-branches.json").read_text())["files"]:
        raise ValueError("different validation draws")
    results = {h: {} for h in ROLES}
    for n in sorted({len(r[3]) for r in data}):
        batch = [x for x in data if len(x[3]) == n]
        scores = all_scores(
            [(r, np.zeros(n)) for _, r, *_ in batch], [r[2] for r in batch]
        )
        for j, (h, _, _, parent, y) in enumerate(batch):
            train_test = np.stack([y[:2].mean(0), y[2:4].mean(0), *y[4:]])
            for k, z in scores.items():
                v = contrast(train_test, parent.argmax(), {k: z[j].argmax()})[k]
                v.update(gain(y[4:], z[j]))
                results[h].setdefault(k, Counter()).update(v)
    write(Path("results/graph13-branches.json"), {"roles": results, "files": hashes})


@matched()
def main():
    import torch

    torch.set_num_threads(2)
    if "--verify" in sys.argv:
        report = {}
        for k in ARMS:
            report[k] = {h: verify(k, h) for h in ROLES}
            print(k, report[k], flush=True)
        write(Path("results/graph13-parity.json"), report)
    elif "--branches" in sys.argv:
        branches()
    else:
        panel()


if __name__ == "__main__":
    main()
