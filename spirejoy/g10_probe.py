"""Measure graph sensitivity on identical menus. Verify simulator logits separately."""

import sys
import time
from pathlib import Path

import numpy as np

from g4_probe import movement
from g7_probe import check_live, network, prepare, scores
from g9_collect import ROLES, ROOT, write
from g9_gap import analyze
from g10_edges import adapt, bind
from g10_run import ARMS, BIN, KEYS, OUT, TEST, policy
from kg_panel import fixed
from kg_report import load_vocab

DEST = Path("results/graph10-probe.json")
GAPS = Path("results/graph10-gaps.json")


def model(k, multiplier=1.0, reverse=False):
    import torch

    r = policy(k)
    label = ARMS[k]
    net, w = network(label)
    saved = torch.load(ROOT / label / "joint.pt", map_location="cpu", weights_only=True)
    edge = saved.get("edge", torch.zeros(4, 256))
    if (
        w.tolist() != r["projection"]
        or saved["gate"].tolist() != r["gate"]
        or edge.tolist() != r.get("edge", torch.zeros_like(edge).tolist())
    ):
        raise ValueError("checkpoint mismatch")

    def apply(b, w, s):
        return adapt(
            net, b, w, saved["gate"], s, edge, r.get("gain", 0) * multiplier, reverse
        )

    return net, w, r["scale"], apply


def predict(meta, menus):
    pair = prepare(meta, menus, False)
    bind(network(ARMS["early"])[0], pair[0], [x for x, _ in meta], menus)
    out = {}
    for key in (*KEYS, "half", "reverse", "strongreverse", "quad", "equal", "lateoff"):
        k = {
            "half": "early",
            "reverse": "early",
            "quad": "early",
            "strongreverse": "strong",
            "equal": "strong",
            "lateoff": "late",
        }.get(key, key)
        net, w, scale, adapter = model(
            k,
            {"half": 0.5, "quad": 4}.get(key, 1.0),
            key in ("reverse", "strongreverse"),
        )
        if key == "equal":
            scale = policy("early")["scale"]
        if key == "lateoff":
            scale = 0.0
        out[key] = np.stack(scores(pair, net, w, scale, adapt=adapter))
    linked = np.concatenate([b["adjacent"].any(1).numpy() for b in pair[0]])[
        np.argsort(pair[1])
    ]
    for full, cut in [("early", "cut"), ("strong", "strongcut")]:
        if not np.allclose(
            out[full][~linked.any(1)], out[cut][~linked.any(1)], atol=0.0001, rtol=0
        ):
            raise ValueError("affected unrelated menus")
    return out, linked


def main():
    import torch

    torch.set_num_threads(2)
    rows = list(fixed())
    meta = [(r, x) for _, _, _, r, _, x in rows]
    menus = [(d, r["opts"], r["act"]) for _, _, _, r, d, _ in rows]
    k = np.stack([x for _, x in meta])
    table, links = predict(meta, menus)
    np.savez_compressed(OUT / "fixed.npz", **table, neighbors=links)
    summary = {}
    gaps = {}
    vocab = load_vocab()
    comparisons = [
        ("early", "off"),
        ("early", "cut"),
        ("strong", "strongoff"),
        ("strong", "strongcut"),
        ("boost", "cut"),
        ("quad", "cut"),
        ("strong", "strongreverse"),
        ("early", "reverse"),
        ("late", "lateoff"),
        ("off", "lateoff"),
        ("strongoff", "lateoff"),
        ("strongoff", "off"),
        ("strong", "early"),
        ("equal", "boost"),
        ("early", "late"),
        ("early", "binary"),
    ]
    for h in ROLES:
        idx = [i for i, r in enumerate(rows) if r[0] == h]
        batch = [(h, menus[i][1]) for i in idx]
        summary[h] = {"linked": int(links[idx].any(1).sum())}
        gaps[h] = {}
        for on, off in comparisons:
            a, b = table[off][idx], table[on][idx]
            name = on + "-" + off
            summary[h][name] = movement(a, b, k[idx])
            gaps[h][name] = analyze(batch, vocab, a, b)
        print(
            h,
            [(x, v["changed"]) for x, v in summary[h].items() if x != "linked"],
            flush=True,
        )
    write(GAPS, gaps)
    verify = {}
    for arm in KEYS:
        if "--follow" in sys.argv:
            for _ in range(900):
                if all((OUT / arm / f"{h}-{TEST[0]}.gz").exists() for h in ROLES):
                    break
                time.sleep(1)
        runtime = (OUT, TEST[0], BIN, ARMS[arm], policy(arm))
        adapter = model(arm)[3]
        verify[arm] = {
            h: check_live(arm, h, runtime=runtime, adapt=adapter, bind=bind)
            for h in ROLES
        }
        print(arm, verify[arm], flush=True)
    write(DEST, {"roles": summary, "verified": verify})


if __name__ == "__main__":
    main()
