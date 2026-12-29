"""Secondary decomposition of a combat choice into action families and options."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g65_panel import paired
from g81_gate import predict
from g88_evolution import read
from g88_fights import PANEL
from g89_audit import actor
from g89_play import stamp
from v8_collect import digest

# sts2-rs/crates/sts2-e2e/src/contracts.rs, combat action types.
FAMILIES = {"play": (1, 2), "end": (3,), "potion": (4, 5), "choose": (6, 7, 8)}
KEYS = ("base", "binary", "dense", "self", "fade", "full")


def split(p, q, y, kinds):
    """Symmetric decomposition. Uniform within-group counterfactual if mass is 0."""
    out = {}
    if not (
        np.isclose(sum(p), 1)
        and np.isclose(sum(q), 1)
        and len(p) == len(q) == len(y) == len(kinds)
    ):
        raise ValueError("bad policy")
    between = within = 0.0
    for name, codes in FAMILIES.items():
        mask = np.isin(kinds, codes)
        total = mask.sum()
        if not total:
            continue
        a, b = p[mask], q[mask]
        u, v = a.sum(), b.sum()
        x = (a / u if u > 0 else np.full(total, 1 / total)) @ y[mask]
        z = (b / v if v > 0 else np.full(total, 1 / total)) @ y[mask]
        between += (u - v) * (x + z) / 2
        within += (u + v) * (x - z) / 2
        out[name + "_within"] = float((u + v) * (x - z) / 2)
        out[name + "_diff"] = float(u - v)
        out[name + "_mass"] = float(u)
    delta = (p - q) @ y
    if not np.isin(kinds, sum(FAMILIES.values(), ())).all() or not np.isclose(
        delta, within + between, rtol=0, atol=2e-7
    ):
        raise ValueError("incomplete attribution")
    return dict(out, within=float(within), between=float(between), total=float(delta))


def group(rows):
    return {
        "n": len(rows),
        "value": {
            k: paired([r.get(k, 0.0) for r in rows]) for k in sorted(set().union(*rows))
        },
        "present": {k: sum(k + "_mass" in r for r in rows) for k in FAMILIES},
    }


def main():
    torch.set_num_threads(1)
    data, labels = read()
    pred = {k: predict(actor(k), data) for k in KEYS}
    pred["uniform"] = [np.full(len(y), 1 / len(y)) for y, _ in data]
    out = {
        "source": digest(Path(__file__)),
        "actors": {k: stamp(k) for k in KEYS},
        "panel": digest(PANEL),
        "pairs": {},
    }
    for a, b in [
        ("full", "dense"),
        ("full", "fade"),
        ("self", "dense"),
        ("fade", "self"),
        ("full", "uniform"),
        ("dense", "uniform"),
    ]:
        parts = [
            split(p, q, y[:, 0], r["cls_kind"])
            for p, q, (y, r) in zip(pred[a], pred[b], data, strict=True)
        ]
        out["pairs"][a + "-" + b] = {
            "all": group(parts),
            **{
                h: group(
                    [
                        v
                        for t, v in zip(labels, parts, strict=True)
                        if t.startswith(h + "/")
                    ]
                )
                for h in ("Ironclad", "Silent")
            },
        }
    Path("results/graph89-actions.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
