"""Can the event head distinguish actions at the same early reward screen?"""

import json
import sys
from collections import Counter

import numpy as np
import torch

from v2_env import ROLES, load
from v4_data import TRAIN, D
from v4_explore import origin, schedule, validate
from v4_forecast import fit, predict, projection
from v4_signal import TARGETS, fights, later, summarize
from v4_train import fingerprint, guard, restore, sample

DEST = D / "train" / "contrast"


def center(x):
    return x - x.mean(axis=0)


def contrast_loss(pred, actual):
    """One vector per menu. Separates absolute level from marginal action quality."""
    return np.square(center(pred) - center(actual)).mean(axis=0)


def regression(groups, penalty=1.0):
    # One vote per menu. Work with paired differences and no bias or action IDs.
    z = np.vstack([center(g["x"]) / len(g["x"]) ** 0.5 for g in groups])
    y = np.concatenate([center(g["r"]) / len(g["r"]) ** 0.5 for g in groups])
    return np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ y)


def effects(d, j, model, w):
    arms = validate(d, d["producer"], j)
    arms.sort(key=lambda e: e["path"][j]["selected"])
    p = d["path"][j]
    x = np.stack([projection(p, i) for i in range(len(arms))])
    z = np.stack([later(fights(e), p["seen"]) for e in arms])
    forecast = predict(x, w)
    scores, *_, old = model(sample(d, j))
    if int(scores.argmax()) != p["selected"]:
        raise ValueError("Invalid frozen choice")
    return {
        "x": forecast,
        "z": z,
        "prior": old.sigmoid().numpy(),
        "scores": scores.numpy(),
        "r": np.asarray([summarize(e)["value"] for e in arms]),
        "win": np.asarray([e["outcome"] == "won" for e in arms]),
    }


def evaluation(rows):
    counter = Counter()
    for g in rows:
        counter["menus"] += 1
        counter["actions"] += len(g["r"])
        counter["multiple_wins"] += int(g["win"].sum() > 1)
        counter["all_won"] += int(g["win"].all())
        counter["all_lost"] += int(not g["win"].any())
        counter["any_viable_alternative"] += int(
            g["win"].sum() > int(g["win"][g["scores"].argmax()])
        )
        a = g["scores"].argmax()
        b = (g["scores"] + 4 * g["estimate"]).argmax()
        counter["choice_changes"] += int(a != b)
        counter["original_wins"] += int(g["win"][a])
        counter["revised_wins"] += int(g["win"][b])
    out = dict(counter)
    for name in ("prior", "x", "zero"):
        gaps = []
        for g in rows:
            pred = g[name] if name != "zero" else np.zeros_like(g["z"])
            gaps.append(contrast_loss(pred, g["z"]))
        out[{"prior": "v4", "x": "afterstate", "zero": "no_action_effect"}[name]] = (
            dict(zip(TARGETS, np.mean(gaps, axis=0).tolist(), strict=True))
        )
    out["return_null_mse"] = float(
        np.mean([np.square(center(g["r"])).mean() for g in rows])
    )
    out["return_mse"] = float(
        np.mean([np.square(center(g["r"]) - g["estimate"]).mean() for g in rows])
    )
    return out


@torch.inference_mode()
def experiment():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    model = restore()
    stamp = fingerprint(model)
    meta = json.loads((D / "training.json").read_text())
    if meta["fingerprint"] != stamp:
        raise ValueError("Unexpected policy")
    work = list(schedule(meta))
    result = {"policy": stamp}
    DEST.mkdir(parents=True, exist_ok=True)
    for c in ROLES:
        # Exclude all PPO examples from the fold's seeds when fitting forecasts.
        # The frozen V4 policy itself was trained on all PPO trajectories.
        examples = []
        for i, s in enumerate(TRAIN):
            d = origin(meta, c, i, s)
            h = fights(d)
            for p in d["path"]:
                z = later(h, p["seen"])
                if p["type"] == 10 and z is not None:
                    examples.append((i % 4, projection(p, p["selected"]), z))
        fold, x, y = map(np.asarray, zip(*examples, strict=True))
        groups = []
        for k in range(4):
            # Same fixed shrinkage for all roles. No selection against the test panel.
            w = fit(x[fold != k], y[fold != k], 100)
            train = []
            val = []
            for role, i, j in work:
                if role != c:
                    continue
                f = D / "train" / "early" / stamp / f"{c}-{TRAIN[i]}.gz"
                d = load(f)
                if d["producer"] != stamp or (d["role"], d["seed"]) != (c, TRAIN[i]):
                    raise ValueError("Source mismatch")
                g = effects(d, j, model, w)
                (val if i % 4 == k else train).append(g)
            beta = regression(train)
            for g in val:
                g["estimate"] = center(g["x"]) @ beta
            groups.extend(val)
        np.save(DEST / f"{c}.npy", regression(groups))
        result[c] = evaluation(groups)
        print(c, result[c], flush=True)
    (DEST / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    experiment()
