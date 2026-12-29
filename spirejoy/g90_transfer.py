"""Hold the combat input constant while crossing weight and search interventions."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g81_gate import predict
from g89_eval import file
from g90_audit import actor
from g90_play import BASE, stamp
from g90_recheck import ACTORS, OLD, ROOT, TARGETS
from v8_collect import digest

WEIGHTS = ("binary", "prior", "long", "full")


def read(key, ref):
    data = []
    for s, idx, checksum in ref["indices"]:
        p = ROOT / f"{s}-{key}-{idx}.npz"
        if digest(p) != checksum:
            raise ValueError("different position")
        with np.load(p, allow_pickle=False) as z:
            row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        if row["index"] != idx or not row["hit"].any() or not row["is_combat"]:
            raise ValueError("invalid menu")
        data.append((s, row))
    if not data or len(data) != ref["n"]:
        raise ValueError("incomplete recheck")
    return data


def compare(key, ref, models):
    data = read(key, ref)
    out = {}
    for mode in ("raw", *ACTORS):
        for _, r in data:
            x = np.zeros((r["n_classes"], 10), np.float32)
            if mode != "raw":
                x[:, 0] = r[mode]
            r["edge"] = x
        for k, n in models.items():
            p = predict(n, data)
            rows = [
                (s, v[r["hit"]].sum(), bool(r["hit"][v.argmax()]))
                for v, (s, r) in zip(p, data, strict=True)
            ]
            by_run = [
                np.mean([v for j, v, _ in rows if j == s])
                for s in sorted({s for s, _ in data})
            ]
            mean = float(np.mean([v for _, v, _ in rows]))
            if k == "prior" and abs(mean - ref["mass"][mode]) > 5e-6:
                raise ValueError("failed prior parity")
            out.setdefault(k, {})[mode] = {
                "mass": mean,
                "top": sum(t for _, _, t in rows),
                "per_run": float(np.mean(by_run)),
            }
    return out


def main():
    torch.set_num_threads(1)
    path = BASE / "recheck.json"
    saved = json.loads(path.read_text())
    receipt = saved["receipt"]
    if (
        receipt["policies"] != {k: stamp(k) for k in ACTORS}
        or receipt["games"] != digest(file("full"))
        or receipt["against"] != digest(OLD)
        or receipt["code"] != digest(Path("g90_recheck.py"))
    ):
        raise ValueError("diagnostics changed")
    out = {
        "source": digest(Path(__file__)),
        "receipt": receipt,
        "models": {k: stamp(k) for k in WEIGHTS},
        "records": digest(path),
        "effect_fields": [
            "clear",
            "terminal_joy",
            "battle_joy",
            "through",
            "after",
            "won",
        ],
        "cards": {},
    }
    models = {k: actor(k) for k in WEIGHTS}
    for key in TARGETS:
        ref = saved["cards"][key]
        out["cards"][key] = {k: v for k, v in ref.items() if k != "indices"}
        out["cards"][key]["policies"] = compare(key, ref, models)
    Path("results/graph90-transfer.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
