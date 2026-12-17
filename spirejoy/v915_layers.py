"""Offline decomposition of changes in frozen menu scores across three parameter groups."""

import gzip
import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from v8_fork import TEST, path
from v8_fork_replay import screens
from v8_model import pack, read_policy
from v9_collect import ROLES, weights
from v98_scale import measure

GROUPS = ("shared", "build_block", "policy_head")


def group(name):
    if name.startswith("head_ooc."):
        return 2
    if name.startswith(("blocks.3.", "norm.")):
        return 1
    return 0


def hybrids(old, new):
    source, trial = old.state_dict(), new.state_dict()
    if set(source) != set(trial):
        raise ValueError("incompatible policies")
    models = []
    for mask in range(8):
        net = deepcopy(old)
        net.load_state_dict(
            {k: (trial if mask & (1 << group(k)) else source)[k] for k in source}
        )
        models.append(net.eval())
    return models


def decompose(menus):
    """Average marginal vector over all six insertion orders, then project on total."""
    centered = []
    for z in menus:
        if (
            z.ndim != 2
            or z.shape[0] != 8
            or z.shape[1] == 0
            or not np.isfinite(z).all()
        ):
            raise ValueError("expected all eight finite menus")
        x = z.astype(np.float64)
        centered.append(x - x.mean(axis=1, keepdims=True))
    all_z = np.concatenate(centered, axis=1)
    base = all_z[0]
    delta = all_z[7] - base
    if not base @ base or not delta @ delta:
        raise ValueError("degenerate change")
    parts = np.zeros((3, len(base)))
    for order in permutations(range(3)):
        mask = 0
        for g in order:
            nxt = mask | (1 << g)
            parts[g] += (all_z[nxt] - all_z[mask]) / 6
            mask = nxt
    if not np.allclose(parts.sum(axis=0), delta, rtol=1e-9, atol=1e-10):
        raise ValueError("decomposition does not add up")
    result = {}
    for i, k in enumerate(GROUPS):
        part = parts[i]
        scale = float((part @ base) / (base @ base))
        result[k] = {
            "projection": float((part @ delta) / (delta @ delta)),
            "scale_increment": scale,
            "rms": float(np.sqrt(np.mean(part**2))),
            "residual_rms": float(np.sqrt(np.mean((part - scale * base) ** 2))),
            "isolated_lead_changes": sum(
                int(z[0].argmax() != z[1 << i].argmax()) for z in menus
            ),
        }
    return result


@torch.no_grad()
def run(before, after):
    if not all(
        (p / "usage.complete").exists() or (p / "complete").exists()
        for p in (before, after)
    ):
        raise ValueError("missing frozen checkpoint")
    nets = hybrids(
        *(read_policy(weights(p / "V9")[0])[0].eval() for p in (before, after))
    )
    expected = json.loads((after / "scale.json").read_text())
    results = {}
    for r in ROLES:
        rows = []
        for s in TEST:
            p = path("fork", r, s)
            with gzip.open(p) as f:
                rows.extend(screens(p.with_suffix(".screens.gz"), json.load(f)))
        rows.sort(key=lambda x: x["n_tok"])
        menus = []
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            b = pack(batch)
            z = torch.stack([n.policy(b) for n in nets]).numpy()
            menus.extend(z[:, j, : row["n_classes"]] for j, row in enumerate(batch))
        actual = measure([z[[0, 7]] for z in menus])
        if any(
            not np.isclose(v, expected[r][k], rtol=1e-6, atol=1e-8)
            for k, v in actual.items()
        ):
            raise ValueError("failed to recover fixed-menu endpoints")
        results[r] = decompose(menus)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = run(args.before, args.after)
    (args.after / "layers.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)
