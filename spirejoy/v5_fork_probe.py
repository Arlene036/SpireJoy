"""Can the build correction rank alternatives? One-step probes, no policy promotion."""

import json
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from metrics import measure
from v2_env import ROLES, load
from v2_signal import clean
from v4_audit import options
from v4_contrast import center, contrast_loss
from v4_data import TRAIN, D
from v4_explore import schedule, validate
from v4_forecast import projection
from v4_signal import TARGETS, fights, later, summarize
from v4_train import fingerprint, guard, sample
from v5_train import restore

DEST = D / "train" / "fork_probe"


def realization(e, seen, key):
    """Diagnostic only. Count same-name matches after a manual play within the fight."""
    active = set()
    uses = links = after = 0
    for r, event in zip(e["trace"][seen:], e["events"][seen:], strict=True):
        # Event rows describe the interval before the current decision.
        links += event["linked"]
        if r[0] in active:
            after += event["linked"]
        if r[6] == "play" and r[4] and clean(r[4]) == clean(key):
            active.add(r[0])
            uses += 1
    return {
        "arms": 1,
        "wins": int(e["outcome"] == "won"),
        "played": int(uses > 0),
        "manual_plays": uses,
        "subsequent_links": links,
        "links_in_fight_after_play": after,
        "arms_with_link_after_play": int(after > 0),
    }


def menu(d, j, model):
    arms = sorted(validate(d, d["producer"], j), key=lambda e: e["path"][j]["selected"])
    p = d["path"][j]
    events = np.stack([later(fights(e), p["seen"]) for e in arms])
    if events.ndim != 2 or events.shape[1] != len(TARGETS):
        raise ValueError("Unobserved horizon")
    x = sample(d, j)
    logits, _, _, prior, pred = model(x)
    hidden = model.representation(x).numpy()
    projected = np.stack([projection(p, k) for k in range(len(arms))])
    base = prior.numpy()
    correction = logits.numpy() - base
    return {
        "scores": {
            "instinct": base,
            "v5": logits.numpy(),
            "half_prior": 0.5 * base + correction,
            "no_prior": correction,
        },
        "win": np.asarray([e["outcome"] == "won" for e in arms], int),
        "highlight": np.asarray(
            [measure(dict(e, char=e["role"]))["fun"] for e in arms], int
        ),
        "utility": np.asarray([summarize(e)["value"] for e in arms]),
        "observed": events,
        "predicted": pred.sigmoid().numpy(),
        "x": np.hstack([hidden, projected]),
    }


def design(groups):
    # Within-state deviations give no credit for predicting that a whole run is easy.
    # The final 8 targets are experiments on component availability, not action bonuses.
    def responses(g):
        return np.column_stack([g["utility"], g["observed"]])

    x = np.vstack([center(g["x"]) / len(g["x"]) ** 0.5 for g in groups])
    y = np.vstack([center(responses(g)) / len(g["x"]) ** 0.5 for g in groups])
    scale = np.maximum(0.05, x.std(0))
    x = x / scale
    w = np.linalg.solve(x.T @ x + len(x) * np.eye(x.shape[1]), x.T @ y) / scale[:, None]
    return w


def evaluate(groups):
    summaries = defaultdict(list)
    contrasts = defaultdict(list)
    utility_errors = defaultdict(list)
    for i, g in enumerate(groups):
        # Exclude this start and every arm sharing it from the readout fit.
        w = design([x for k, x in enumerate(groups) if k % 4 != i % 4])
        pred = center(g["x"]) @ w
        for key, z in [
            ("no_change", np.zeros_like(g["observed"])),
            ("v5", g["predicted"]),
            ("paired_readout", pred[:, 1:]),
        ]:
            contrasts[key].append(contrast_loss(z, g["observed"]))
        utility_errors["no_change"].append(np.square(center(g["utility"])).mean())
        utility_errors["paired_readout"].append(
            np.square(center(g["utility"]) - pred[:, 0]).mean()
        )
        scores = {**g["scores"], "paired_readout": pred[:, 0]}
        for label, values in scores.items():
            k = values.argmax()
            summaries[label].append(
                [
                    int(k != scores["v5"].argmax()),
                    g["win"][k],
                    g["highlight"][k],
                    g["utility"][k],
                ]
            )
    out = {
        "menus": len(groups),
        "arms": sum(len(g["win"]) for g in groups),
        "policies": {},
    }
    for label, rows in summaries.items():
        changed, win, high, ret = np.array(rows).T
        delta = ret - np.array(summaries["v5"])[:, 3]
        boot = np.random.default_rng(5207).choice(delta, (10000, len(rows))).mean(1)
        out["policies"][label] = {
            "changed_vs_v5": int(changed.sum()),
            "wins": int(win.sum()),
            "highlights": int(high.sum()),
            "mean_utility": float(ret.mean()),
            "utility_delta_vs_v5_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    out["within_menu_mse"] = {
        k: dict(zip(TARGETS, np.mean(v, axis=0).tolist(), strict=True))
        for k, v in contrasts.items()
    }
    out["utility_mse"] = {k: float(np.mean(v)) for k, v in utility_errors.items()}
    return out


@torch.inference_mode()
def main():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    model = restore()
    meta = json.loads((D / "training.json").read_text())
    stamp = meta["fingerprint"]
    out = {"continuation": stamp, "policy": fingerprint(model)}
    followup = {c: defaultdict(Counter) for c in ROLES}
    groups = defaultdict(list)
    for c, i, j in schedule(meta):
        d = load(D / "train" / "early" / stamp / f"{c}-{TRAIN[i]}.gz")
        if (d["role"], d["seed"], d["producer"]) != (c, TRAIN[i], stamp):
            raise ValueError("Mismatched branch data")
        groups[c].append(menu(d, j, model))
        # Keep card identities entirely outside the fitted matrices.
        point = d["path"][j]
        names = options(point)
        for e in [d, *d["siblings"]]:
            a = e["path"][j]["selected"]
            if point["kinds"][a] == 17:
                followup[c][names[a]].update(realization(e, point["seen"], names[a]))
    DEST.mkdir(parents=True, exist_ok=True)
    for c in ROLES:
        out[c] = evaluate(groups[c])
        out[c]["forced_card_arms"] = dict(sorted(followup[c].items()))
        out[c]["any_winning_branch"] = sum(int(g["win"].any()) for g in groups[c])
        out[c]["any_highlight_branch"] = sum(
            int(g["highlight"].any()) for g in groups[c]
        )
        print(c, out[c]["policies"], flush=True)
    (DEST / "report.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
