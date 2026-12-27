"""Menu-centered action values. Counterfactual suffixes are labels only."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g52_audit import ci
from g55_bank import FIELDS
from g60_audit import model
from g61_bank import BASE, SPLITS, rows, tasks
from v8_collect import digest


def panel(split):
    meta = json.loads((BASE / split / "complete.json").read_text())
    jobs = [
        t
        for t, d in zip(tasks(split), meta["files"], strict=True)
        if d not in ("none", "cap")
    ]
    for t, r in zip(jobs, rows(split), strict=True):
        if (t[1], t[-1]) != (r["hero"], r["kind"]):
            raise ValueError("misordered sample")
        yield dict(r, opening=t[2])


def fold(s):
    start, n, _ = SPLITS["fit"]
    if not start <= s < start + n:
        raise ValueError("non-training opening")
    return (s - start) * 4 // n


def center(x):
    return x - x.mean(axis=0, keepdims=True)


def utility(r):
    a = r["returns"]
    get = lambda name: a[:, :, FIELDS.index(name)]
    y = 0.5 * (get("win") + get("joy")) + 0.30 * r["future_progress"]
    if r["is_combat"]:
        y = y + 0.25 * get("clear1")
    return y


@torch.no_grad()
def features(net, rs):
    combat = bool(rs[0]["is_combat"])
    if not all(bool(r["is_combat"]) == combat for r in rs):
        raise ValueError("mixed towers")
    head = net.base.head_combat if combat else net.base.head_ooc
    got = []

    def hook(m, args):
        got.append(args)

    h = head.register_forward_pre_hook(hook)
    try:
        for lo in range(0, len(rs), 48):
            part = rs[lo : lo + 48]
            b, e, _, _ = batch(part)
            raw = net.logits(b, torch.zeros_like(e))
            option, state, kind = got.pop()
            hid = F.silu(
                head.opt(option) + head.kind(kind) + head.state(state)[:, None, :]
            )
            # Bounded public features. No action index or opening identifier.
            blocks = [
                F.normalize(x, dim=-1)
                for x in (option, kind, option * state[:, None, :], hid)
            ]
            for i, r in enumerate(part):
                n = r["n_classes"]
                score = raw[i, :n].numpy().astype(float)
                if combat:
                    bonus = r["bonus"].astype(float)
                    edge = np.column_stack([bonus / 9, (bonus == 0).astype(float)])
                else:
                    edge = r["edge"].astype(float)
                    bonus = edge @ net.edges.numpy(force=True)
                if np.max(abs(score + bonus - r["logits"])) > 5e-4:
                    raise ValueError("wrong teacher")
                x = np.column_stack(
                    [
                        *[v[i, :n].numpy() for v in blocks],
                        np.tanh(score / 5),
                        np.tanh(edge),
                    ]
                )
                yield center(x)
    finally:
        h.remove()


def ridge(data, xs, reg=0.004):
    # Each menu contributes exactly one unit of weight regardless of cardinality.
    a = []
    b = []
    for r, x in zip(data, xs, strict=True):
        w = np.sqrt(len(x))
        a.append(x / w)
        b.append(center(utility(r).mean(0)) / w)
    x, y = np.concatenate(a), np.concatenate(b)
    return np.linalg.solve(x.T @ x + reg * len(data) * np.eye(x.shape[1]), x.T @ y)


def crossfit(data, xs):
    folds = np.array([fold(r["opening"]) for r in data])
    models = []
    for k in range(4):
        ix = np.where(folds != k)[0]
        models.append(ridge([data[i] for i in ix], [xs[i] for i in ix]))
    return [x @ models[k] for x, k in zip(xs, folds, strict=True)]


def summarize(rs, preds):
    diffs = []
    mse = []
    cross = []
    probs = []
    for r, p in zip(rs, preds, strict=True):
        y = utility(r)
        q = y.mean(0)
        top = p == p.max()
        diffs.append(q[top].mean() - q.mean())
        mse.append([(center(q) ** 2).mean(), ((center(q) - p) ** 2).mean()])
        cross.append(
            np.mean([v[u == u.max()].mean() - v.mean() for u, v in (y, y[::-1])])
        )
        probs.append(r["returns"].mean(0)[top].mean(0) - r["returns"].mean((0, 1)))
    return {
        "menus": len(rs),
        "actions": sum(len(p) for p in preds),
        "repeated": ci(np.array(cross)),
        "top": ci(np.array(diffs)),
        "mse": np.mean(mse, 0).tolist(),
        "delta": {k: ci(v) for k, v in zip(FIELDS, np.array(probs).T, strict=True)},
    }


def main():
    torch.set_num_threads(1)
    net = model("full")
    trained = list(panel("fit"))
    logs = {"code": digest(Path(__file__)), "fit": digest(BASE / "fit/complete.json")}
    arrays = {}
    for cb, kind in enumerate(("draft", "combat")):
        rs = [r for r in trained if r["kind"] == kind]
        xs = list(features(net, rs))
        pred = crossfit(rs, xs)
        score = summarize(rs, pred)
        gate = bool(score["top"][0] > 0)
        arrays[kind] = np.concatenate(pred) * float(gate)
        arrays[kind + "_weights"] = ridge(rs, xs)
        logs[kind] = {"enabled": gate, "oof": score}
        print(kind, len(rs), score["top"], score["mse"], gate, flush=True)
    np.savez(BASE / "targets.npz", **arrays)
    logs["targets"] = digest(BASE / "targets.npz")
    (BASE / "critic.json").write_text(encode(logs))
    if not (BASE / "hold/complete.json").exists():
        return
    held = list(panel("hold"))
    logs["hold"] = digest(BASE / "hold/complete.json")
    for h in HEROES:
        logs[h] = {}
        for tag in ("draft", "combat", "late", "cb_late"):
            rs = [r for r in held if r["kind"] == tag and r["hero"] == h]
            k = "combat" if rs[0]["is_combat"] else "draft"
            pred = [x @ arrays[k + "_weights"] for x in features(net, rs)]
            logs[h][tag] = summarize(rs, pred)
            print(h, tag, len(rs), logs[h][tag]["top"], flush=True)
    Path("results/graph61-critic.json").write_text(encode(logs) + "\n")


if __name__ == "__main__":
    main()
