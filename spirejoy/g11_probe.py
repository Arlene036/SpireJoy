"""Separate use of an edge from use of its direction on role-reversing deck pairs."""

import sys
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_fit import features
from g7_probe import check_live, network, prepare, scores
from g9_collect import ROLES, ROOT, write
from g10_edges import adapt, bind
from g10_transfer import shift
from g11_eval import wait_for
from g11_run import ARMS, BIN, OUT, TEST, policy
from kg_monitor import contexts
from kg_panel import fixed
from relay_context import transplant

DEST = Path("results/graph11-probe.json")
COMPARE = [
    ("joy", "off"),
    ("cut", "off"),
    ("joy", "cut"),
    ("joy", "joyswap"),
    ("win", "wcut"),
    ("split", "swap"),
    ("split", "splitoff"),
    ("split", "splitcut"),
    ("deep", "deepswap"),
    ("deep", "deepcut"),
    ("deep", "deepoff"),
    ("deep", "wdeep"),
    ("deep", "split"),
    ("split", "joy"),
    ("splitoff", "off"),
    ("deepoff", "splitoff"),
]


def sides(deck, opts, act):
    # +1 means a held card requests this offer only. -1 means the reverse only.
    x = features(deck, opts, act)
    return (x[:, 0] > 0).astype(int) - (x[:, 4] > 0).astype(int)


def augment(rows, ix, meta, menus):
    pairs = {h: [] for h in ROLES}
    for i, (h, s, f, r, d, _) in enumerate(rows):
        opts, act = r["opts"], r["act"]
        start = sides(d, opts, act)
        if not start.any():
            continue
        candidates = []
        for j in ix[h]:
            _, t, f2, v, d2, _ = rows[j]
            if t == s or act != v["act"] or abs(len(d2) - len(d)) > 2:
                continue
            for c in np.flatnonzero(start * sides(d2, opts, act) < 0):
                candidates.append((abs(len(d) - len(d2)), abs(f - f2), j, int(c)))
        if not candidates:
            continue
        _, _, j, c = min(candidates)
        a, b = (i, len(meta)) if start[c] > 0 else (len(meta), i)
        pairs[h].append((a, b, c, 3))
        _, _, _, state, other, _ = rows[j]
        meta.append((transplant(state, r), np.zeros(4)))
        menus.append((other, opts, act))
    return pairs


def attach_model(key):
    import torch

    r = policy(key)
    net, w = network(ARMS[key])
    v = torch.load(ROOT / ARMS[key] / "joint.pt", map_location="cpu", weights_only=True)
    edge = v["edge"]
    if key == "swap":
        edge = edge[[1, 0, 3, 2]]
    if (
        w.tolist() != r["projection"]
        or v["gate"].tolist() != r["gate"]
        or edge.tolist() != r["edge"]
    ):
        raise ValueError("adapter drift")

    def adapter(mode):
        def transform(b, w, s):
            return adapt(
                net,
                b,
                w,
                v["gate"],
                s,
                edge,
                0 if mode == "cut" else r["gain"],
                mode == "swap",
            )

        return transform

    return net, w, r["scale"], adapter


def predict(meta, menus, keys):
    pair = prepare(meta, menus, False)
    bind(network(ARMS["joy"])[0], pair[0], [r for r, _ in meta], menus)
    results = {}
    for k in keys:
        net, w, s, fn = attach_model(k)
        for m in ("", "cut", "swap", "off"):
            vals = scores(pair, net, w, 0 if m == "off" else s, adapt=fn(m))
            name = k + m
            if k == "joy":
                name = {"joycut": "cut", "joyoff": "off"}.get(name, name)
            if name == "wincut":
                name = "wcut"
            if name == "splitswap":
                name = "swap"
            results[name] = np.stack(vals)
        print(k, len(meta), flush=True)
    return results


def responses(z, pairs):
    if not pairs:
        return {"n": 0}
    delta = shift(z, pairs)
    a, b, c, _ = np.asarray(pairs).T
    pick = z.argmax(1)
    return {
        "n": len(delta),
        "positive": int((delta > 1e-4).sum()),
        "negative": int((delta < -1e-4).sum()),
        "mean": float(delta.mean()),
        "when_held_needs_offer": int((pick[a] == c).sum()),
        "when_offer_needs_held": int((pick[b] == c).sum()),
    }


def panel(quick=False):
    import torch

    torch.set_num_threads(2)
    meta, ix, pairs = contexts()
    original = list(fixed())
    rows = complete(original, ix, pairs, np.stack([k for _, k in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    pressure = augment(original, ix, meta, menus)
    keys = ["joy", "win", "split"]
    if not quick:
        keys.extend(["deep", "wdeep"])
    pred = predict(meta, menus, keys)
    n = len(original)
    with np.load(OUT.parent / "g10" / "fixed.npz") as prior:
        for k, old in [
            ("joy", "strong"),
            ("off", "strongoff"),
            ("cut", "strongcut"),
            ("joyswap", "strongreverse"),
        ]:
            np.testing.assert_allclose(pred[k][:n], prior[old], atol=1e-4, rtol=1e-5)
    report = {}
    raw = np.stack([k for _, k in meta])
    for h in ROLES:
        moves = {}
        sensitivity = {}
        for a, b in COMPARE:
            if a not in pred or b not in pred:
                continue
            moves[a + "-" + b] = movement(pred[b][ix[h]], pred[a][ix[h]], raw[ix[h]])
        for k, z in pred.items():
            sensitivity[k] = {
                "gap": conditional(z, pairs[h]),
                "opposite": responses(z, pressure[h]),
            }
        report[h] = {"moves": moves, "context": sensitivity}
        print(h, {k: v["changed"] for k, v in moves.items()}, flush=True)
        print(
            h,
            {
                k: (
                    x["gap"]["positive"],
                    x["opposite"].get("positive"),
                    x["opposite"]["n"],
                )
                for k, x in sensitivity.items()
            },
            flush=True,
        )
    if not quick:
        np.savez_compressed(OUT / "fixed.npz", **{k: v[:n] for k, v in pred.items()})
        write(DEST, report)
    return report


def verify():
    import torch

    torch.set_num_threads(2)
    out = {}
    for k, label in ARMS.items():
        for h in ROLES:
            wait_for(OUT / k / f"{h}-{TEST[0]}.gz")
        rt = (OUT, TEST[0], BIN, label, policy(k))
        fn = attach_model(k)[-1]("")
        out[k] = {h: check_live(k, h, runtime=rt, adapt=fn, bind=bind) for h in ROLES}
        print(k, out[k], flush=True)
    write(Path("results/graph11-parity.json"), out)


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    else:
        panel("--quick" in sys.argv)
