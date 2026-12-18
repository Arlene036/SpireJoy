"""Diagnostic only. Value of changing just the initial choice on held simulator streams."""

from collections import Counter, defaultdict

import numpy as np

import mesh_observe
from joy16_replay import strip, traces
from joy16_rewards import load
from joy17_eval import ALL, ROOT, actors
from joyrm.joy16 import Joy16RewardModel
from joyrm.wake import thin
from junction_data import menu, write
from mesh_fit import comparisons
from pulse_reward import Pulse
from relay_cache import model_for
from v9_collect import ROLES, digest
from wake_rewards import held


def policies(items):
    import torch

    from loom_batches import collate
    from loom_net import forward

    torch.set_num_threads(1)
    b = collate([menu(row) for row, _, _ in items], None)
    net = model_for("binary")
    if not b["legal"].all() or b["legal"].shape != (160, 4):
        raise ValueError("not all legal actions are represented")
    result = {}
    with torch.no_grad():
        for label in ("parent", *ALL):
            if label != "parent":
                checkpoint = actors(label)[-1].parent / "joint.pt"
                net.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)[
                        "model"
                    ]
                )
            z = forward(net, b)[0]
            if label == "parent" and not torch.allclose(z, b["z"], atol=1e-4):
                raise ValueError("different parent logits")
            raw = z * b["temp"][:, None]
            result[label] = np.eye(4)[raw.argmax(1).numpy()]
            if label == "joy17":
                for temp in (1.0, 1.5, 2.5):
                    result[f"sample_{temp}"] = (raw.double() / temp).softmax(1).numpy()
    return result


def panel():
    judge = Joy16RewardModel()
    pulse = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    extra = ((key, g) for _, key, _, train, g in traces(False) if not train)
    for (k, archived), (key, g) in zip(held(), extra, strict=True):
        if key != k[0] or mesh_observe.strip(strip(g)) != archived:
            raise ValueError("changed held trajectory")
        role = key.split("-")[0]
        p = pulse[role]
        high = g["won"] and p.target(thin(archived)) >= p.reference["cut"]
        rows[k].append([g["won"], high, judge.evaluate(g)["reward"]])
    if len(rows) != 160 or sum(map(len, rows.values())) != 784:
        raise ValueError("incomplete held streams")
    return {k: np.array(v).reshape(-1, 4, 3).mean(0) for k, v in rows.items()}


def intervals(by_opening):
    """Preserve every menu and both characters of a sampled opening together."""
    groups = list(by_opening.values())
    n = len(groups)
    idx = np.random.default_rng(1702).integers(n, size=(5000, n))
    sizes = np.array([g["menus"] for g in groups])
    out = {}
    for label in groups[0]:
        if label == "menus":
            continue
        x = np.stack([g[label] for g in groups])
        estimated = x.sum(0) / sizes.sum()
        boots = x[idx].sum(1) / sizes[idx].sum(1)[:, None]
        bounds = np.quantile(boots, [0.025, 0.975], axis=0)
        out[label] = dict(
            zip(
                ("games", "high", "payment"),
                np.vstack((estimated, bounds)).T.tolist(),
                strict=True,
            )
        )
    return {"openings": n, "against_parent": out}


def run():
    tests = panel()
    train = list(comparisons(load()))
    draws = policies(train)
    if tests.keys() != {(r["key"], r["idx"]) for r, _, _ in train}:
        raise ValueError("incompatible fork population")
    totals = defaultdict(lambda: defaultdict(Counter))
    grouped = defaultdict(Counter)
    for i, (row, y, _) in enumerate(train):
        k = row["key"], row["idx"]
        m = y[:, :, 1].mean(0)
        best = m == m.max()
        parent = draws["parent"][i]
        prediction = {tag: x[i] for tag, x in draws.items()}
        prediction["best_fit"] = best / best.sum()
        group = grouped[row["key"].split("-")[1]]
        group["menus"] += 1
        for tag, a in prediction.items():
            group[tag] += (a - parent) @ tests[k]
        for h in ("overall", row["key"].split("-")[0]):
            summary = totals[h]
            for tag, a in prediction.items():
                w, z, r = a @ tests[k]
                summary[tag].update(
                    menus=1,
                    games=float(w),
                    high=float(z),
                    payment=float(r),
                    fit=float(a @ m),
                    switch=float(1 - parent @ a),
                    unique=int(best.sum() == 1),
                    unique_match=float((a @ best) if best.sum() == 1 else 0),
                )
    write(
        ROOT / "transfer.json",
        {
            "weights": {k: digest(actors(k)[-1]) for k in ALL},
            "summary": totals,
            "uncertainty": intervals(grouped),
        },
    )
    for name, values in totals["overall"].items():
        print(name, values)


if __name__ == "__main__":
    run()
