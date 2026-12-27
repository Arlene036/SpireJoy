"""Test relation specificity with the same candidate set and same multiset of bonuses."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_audit import infer
from g65_panel import paired
from g66_graph import test_menu
from g67_audit import load
from g67_panel import FOLDER, KEYS, ROOTS
from g67_play import ARMS, folder
from v8_collect import digest


def samples():
    p = Path("results/graph67-panel.json")
    report = json.loads(p.read_text())
    sources = [FOLDER / f"{h}-{s}.json" for s in ROOTS for h in HEROES]
    if list(map(digest, sources)) != report["order"]:
        raise ValueError("changed panel")
    for f in sources:
        r = json.loads(f.read_text())
        if r["status"] != "ok":
            continue
        b = f.with_suffix(".npz")
        if digest(b) != r["tokens"]:
            raise ValueError("changed tokens")
        with np.load(b) as items:
            yield r, {k: v.item() if v.ndim == 0 else v for k, v in items.items()}


def main():
    torch.set_num_threads(1)
    rs, data = zip(*samples(), strict=True)
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(Path("results/graph67-panel.json")),
        "weights": {},
    }
    logits = {}
    for k in (*KEYS, "bare"):
        f = folder(ARMS[k])
        net = load(f)
        out["weights"][k] = digest(f / "scratch.pt")
        logits[k] = infer(net, data, "off")
    for h in HEROES:
        out[h] = {}
        for scale in (1, 4):
            a = []
            total = 0
            for i, r in enumerate(rs):
                if r["hero"] != h:
                    continue
                total += 1
                active = r["actors"]
                raw = {k: np.array(v[i], float) for k, v in logits.items()}
                bias = np.array(active["full"]["bias"])
                for k in KEYS:
                    np.testing.assert_allclose(
                        active[k]["z"], raw[k] + bias, atol=5e-4, rtol=0
                    )
                returns = {k: np.array(v["outcomes"]) for k, v in active.items()}
                v = test_menu(raw, bias, returns, ~np.array(r["skip"]), scale)
                if v is not None:
                    a.append(v)
            out[h][str(scale)] = {
                "all": total,
                "different": len(a),
                "paired": {k: paired([v[k] for v in a]) for k in a[0]} if a else {},
            }
            print(h, scale, len(a))
    Path("results/graph67-graph.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
