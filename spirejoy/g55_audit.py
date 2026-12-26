"""Independent action comparisons on a frozen continuation policy and fresh seeds."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g52_audit import ci
from g52_ppo import Policy
from g52_train import soft
from g53_audit import infer, load
from g55_bank import BASE, FIELDS, rows
from g55_play import info
from g55_train import MODES, Forecast, manifest, score, targets, usable
from v8_collect import digest


def nets(k):
    if info(k)["source"] != manifest():
        raise ValueError("changed training data")
    m = Policy(True)
    m.load_state_dict(torch.load(BASE / k / "scratch.pt", weights_only=True))
    if m.edges.count_nonzero():
        raise ValueError("unexpected direct bias")
    f = Forecast()
    f.load_state_dict(torch.load(BASE / k / "forecast.pt", weights_only=True))
    return m.eval(), f.eval()


@torch.no_grad()
def predict(actor, probe, items):
    policy = []
    pred = []
    for i in range(0, len(items), 32):
        b, e, _, mask = batch(items[i : i + 32])
        z, u = probe(actor, b, e)
        policy.extend(v[m].numpy().astype(float) for v, m in zip(z, mask, strict=True))
        pred.extend(
            v[m].numpy().astype(float) for v, m in zip(u.sigmoid(), mask, strict=True)
        )
    return policy, pred


def mean_menu(data):
    return np.mean([x["returns"][:, :, 2:].mean((0, 1)) for x in data], 0)


def counts(data):
    q = [r["returns"] for r in data]
    spread = np.array([np.ptp(v.mean(0), 0) > 1e-9 for v in q])
    return {
        "n": len(q),
        "actions": sum(v.shape[1] for v in q),
        "continuations": sum(v.shape[0] * v.shape[1] for v in q),
        "wins": int(sum(v[:, :, 0].sum() for v in q)),
        "spread": dict(zip(FIELDS, spread.sum(0).tolist(), strict=True)),
        "progress_spread": int(spread[:, 2:6].any(1).sum()),
        "label_changes": sum(
            int(targets(r, "terminal")[0].argmax() != targets(r, "joint")[0].argmax())
            for r in data
        ),
    }


def contrast(items, left, right):
    vals = []
    for r, a, b in zip(items, left, right, strict=True):
        p, u = soft(a), soft(b)
        q = r["returns"].mean(0)
        diff = p - u
        vals.append(
            [
                float(a.argmax() != b.argmax()),
                abs(diff).sum() / 2,
                diff @ score(q, True),
                *(diff @ q),
            ]
        )
    x = np.asarray(vals)
    return {
        "n": len(x),
        "changed": int(x[:, 0].sum()),
        "tv": float(x[:, 1].mean()),
        "difference": {
            k: ci(col) for k, col in zip(("combined", *FIELDS), x[:, 2:].T, strict=True)
        },
    }


def skill(data, pred, reference):
    # Subtract each menu's mean to isolate relative action quality from state quality.
    def errors(x, y):
        z = x - y
        return np.stack(
            ((z**2).mean((0, 1)), ((z - z.mean(1, keepdims=True)) ** 2).mean((0, 1)))
        )

    losses = []
    for r, p in zip(data, pred, strict=True):
        q = r["returns"][:, :, 2:]
        losses.append(np.stack([errors(p, q), errors(reference, q)]))
    raw, base = np.mean(losses, axis=0)
    return {
        k: {
            "mse": raw[0, i],
            "constant": base[0, i],
            "centered": raw[1, i],
            "flat": base[1, i],
        }
        for i, k in enumerate(FIELDS[2:])
    }


def rank_future(data, forecasts, logits):
    """Post hoc first-action test. Never use held-out returns to pick an action."""
    values = []
    for row, f, z in zip(data, forecasts, logits, strict=True):
        g = (f[:, 0] + f[:, 1] + f[:, 2] + 2 * f[:, 3]) / 5
        top = g == g.max()
        pick = top / top.sum()
        policy = soft(z)
        # Masked action sets have already been unpadded. The next boss
        # and all three clears have the same weights as in the policy target.
        q = row["returns"].mean(0)
        realized = (q[:, 2] + q[:, 3] + q[:, 4] + 2 * q[:, 5]) / 5
        obs = np.stack([realized, q[:, 1], score(q, True)], 1)
        values.append(
            [
                float(not top[z.argmax()]),
                *((pick - policy) @ obs),
                *((pick - 1 / len(g)) @ obs),
            ]
        )
    keys = ["progress", "joy", "combined"]
    y = np.array(values)
    return {
        "n": len(values),
        "disagree": int(y[:, 0].sum()),
        "vs_policy": {k: ci(y[:, i + 1]) for i, k in enumerate(keys)},
        "vs_uniform": {k: ci(y[:, i + 4]) for i, k in enumerate(keys)},
    }


def transfer(data):
    # Select with two streams and measure the same first choice on a third.
    result = []
    for r in data:
        q = score(r["returns"], True)
        row = []
        for i, test in enumerate(q):
            fit = np.delete(q, i, axis=0).mean(0)
            best = fit == fit.max()
            row.append([fit[best].mean() - fit.mean(), test[best].mean() - test.mean()])
        result.append(np.mean(row, axis=0))
    return [ci(col) for col in np.asarray(result).T]


def probe(models, reference, data, train):
    pred = {"parent": infer(reference, data, "edge")}
    err = max(
        abs(a - x["logits"]).max() for a, x in zip(pred["parent"], data, strict=True)
    )
    if err > 5e-4:
        raise ValueError(("hidden differences", err))
    pred["parent"] = [v.astype(float) for v in pred["parent"]]
    tests = {}
    rankings = {}
    for k, (m, f) in models.items():
        pred[k], aux = predict(m, f, data)
        rankings[k] = rank_future(data, aux, pred[k])
        tests[k] = skill(data, aux, mean_menu(train))
    compare = [
        ("terminal", "parent"),
        ("predict", "terminal"),
        ("joint", "predict"),
        ("joint", "terminal"),
        ("joint", "parent"),
        ("open", "joint"),
    ]
    if not data[0]["is_combat"]:
        for k in ("off", "rotate", "gain"):
            pred[k] = [v.astype(float) for v in infer(models["joint"][0], data, k)]
        compare.extend(
            [("joint", "off"), ("joint", "rotate"), ("gain", "off"), ("gain", "joint")]
        )
    return {
        "reference_error": float(err),
        "train": counts(train),
        "panel": counts(data),
        "skill": tests,
        "forecast_action": rankings,
        "paired": {a + "-" + b: contrast(data, pred[a], pred[b]) for a, b in compare},
        "transfer": transfer(data),
    }


def main():
    torch.set_num_threads(1)
    models = {k: nets(k) for k in MODES}
    root = load("edge")
    out = {
        "files": {},
        "coverage": {},
        "model": {k: digest(BASE / k / "training.json") for k in MODES},
    }
    data = {}
    for part in ("train", "panel"):
        manifest_file = BASE / part / "complete.json"
        out["files"][part] = digest(manifest_file)
        a = list(rows(part))
        rec = Counter(
            x
            for x in json.loads(manifest_file.read_text())["files"]
            if x in ("cap", "none")
        )
        data[part] = [x for x in a if usable(x)]
        out["coverage"][part] = {
            **rec,
            "nonstandard": len(a) - len(data[part]),
            "sampled": counts(a),
        }
    for h in HEROES:
        out[h] = {}
        for kind in ("draft", "combat"):
            groups = [
                [x for x in data[p] if x["hero"] == h and x["kind"] == kind]
                for p in ("panel", "train")
            ]
            out[h][kind] = probe(models, root, *groups)
            print(h, kind, out[h][kind]["panel"], flush=True)
    Path("results/graph55-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
