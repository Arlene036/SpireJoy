"""Read-only temperature pilot for the next iteration on fixed simulator states."""

from collections import defaultdict

import numpy as np

from axis_rollout import OPENINGS
from joy16_eval import ROOT, actors
from junction_data import write
from relay_cache import model_for, paths
from span_data import unpack
from v9_collect import ROLES, digest

N = 8
MODES = ("draft", "build", "combat")
TRIAL = (1.5, 2.5, 1.5)


def stats(p):
    m = p.max(1)
    return np.array(
        [
            m,
            m >= 0.995,
            m >= 0.99995,
            (p < 0.01).sum(1),
            -(p * np.log(p.clip(min=1e-200))).sum(1),
        ]
    ).T


def summarize(z, n, temp):
    legal = np.arange(z.shape[1])[None, :] < n[:, None]
    if (
        not np.all(n >= 2)
        or not np.isfinite(z[legal]).all()
        or np.any(np.asarray(temp) <= 0)
    ):
        raise ValueError("invalid legal actions")
    centered = np.where(legal, z, -np.inf)
    centered -= centered.max(1, keepdims=True)

    def distribution(t):
        e = np.exp(centered / t)
        return e / e.sum(1, keepdims=True)

    p, q = distribution(1), distribution(temp)
    if not np.array_equal(p.argmax(1), q.argmax(1)):
        raise ValueError("changed recommendation rank")
    results = stats(q)
    results[:, 3] -= (~legal).sum(1)
    return np.column_stack([n, results, np.abs(p - q).sum(1) / 2])


def run():
    import torch

    from loom_batches import collate
    from loom_net import forward

    torch.set_num_threads(1)
    samples = defaultdict(list)
    for role in ROLES:
        for seed in OPENINGS[:N]:
            f = paths("binary", role, seed)[1]
            with np.load(f, allow_pickle=False) as data:
                route = data["route"]
            for k, row in zip(
                route, unpack(f, np.zeros(len(route)), np.ones(len(route))), strict=True
            ):
                if len(row["z"]) >= 2:
                    row["route"] = int(k)
                    samples[int(k)].append(row)
    result = {}
    model = model_for("binary")
    with torch.no_grad():
        for label in ("parent", "joy14", "joy16"):
            if label != "parent":
                checkpoint = actors(label)[-1].parent / "joint.pt"
                model.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)[
                        "model"
                    ]
                )
            out = {}
            result[label] = out
            for route, items in samples.items():
                items.sort(key=lambda r: len(r["x"]))
                table = defaultdict(list)
                for i in range(0, len(items), 48):
                    b = collate(items[i : i + 48], None)
                    z, _ = forward(model, b)
                    if label == "parent" and (z - b["z"]).abs().max() > 0.003:
                        raise ValueError("parent logits not reconstructed")
                    # Training logits are divided by the sampling temperature in forward().
                    raw = z.double().numpy() * b["temp"].double().numpy()[:, None]
                    widths = b["legal"].sum(1).numpy()
                    for name, t in [
                        ("unit", 1.0),
                        ("trial", TRIAL[route]),
                        ("sampling", b["temp"].numpy()[:, None]),
                    ]:
                        table[name].append(summarize(raw, widths, t))
                key = MODES[route]
                out[key] = {}
                for mode, values in table.items():
                    x = np.concatenate(values)
                    m = x.mean(0)
                    out[key][mode] = {
                        "rows": len(x),
                        "actions": int(x[:, 0].sum()),
                        "top": float(m[1]),
                        "extreme": int(x[:, 2].sum()),
                        "rounded_four": int(x[:, 3].sum()),
                        "below_one": int(x[:, 4].sum()),
                        "entropy": float(m[5]),
                        "tv": float(m[6]),
                    }
        write(
            ROOT / "temperature.json",
            {
                "first_per_role": N,
                "stats": result,
                "trial": dict(zip(MODES, TRIAL, strict=True)),
                "weights": {
                    name: digest(actors(name)[-1]) for name in ("joy14", "joy16")
                },
            },
        )
        print(result["joy16"])


if __name__ == "__main__":
    run()
