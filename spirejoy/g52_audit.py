"""Evaluate every head on the same public menus and the same three return tables."""

import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g39_model import Context
from g52_panel import PANEL, rows
from g52_play import BASE, check, paths
from g52_train import logits, soft, valid
from v8_collect import digest


def net(key):
    m = Context(True)
    if key in ("two51", "pre51"):
        p = paths(key)[0]
    else:
        p = BASE / key
        check(p)
    missing, extra = m.load_state_dict(
        torch.load(p / "scratch.pt", weights_only=True), strict=False
    )
    if extra or missing != (["link"] if key in ("two51", "pre51") else []):
        raise ValueError("missing weights")
    return m.eval()


@torch.no_grad()
def score(m, key, group, gain):
    b, e, _, mask = batch(group)
    z = logits(m(b, gain * e), mask, b.cls_kind, key in ("split", "tuned", "equal"))
    return [x[: r["n_classes"]].numpy() for r, x in zip(group, z, strict=True)]


def auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    d = positive[:, None] - negative[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def ci(x):
    rng = np.random.default_rng(5252)
    return [
        float(x.mean()),
        *np.quantile(
            x[rng.integers(len(x), size=(3000, len(x)))].mean(1), [0.025, 0.975]
        ).tolist(),
    ]


def metrics(data, z, ref):
    vals = []
    for r, a, b in zip(data, z, ref, strict=True):
        k = r["cls_kind"]
        card = k == 17
        q = r["returns"].sum(2) * 0.5
        p = soft(a.astype(float))
        u = soft(b.astype(float))
        gap = q[:, ~card].ravel() - q[:, card].max(1)
        mean = q.mean(0)
        vals.append(
            [
                float(p[~card].item()),
                int(np.all(gap > 1e-8)),
                int(np.all(gap < -1e-8)),
                int(k[p.argmax()] == 18),
                p @ mean,
                (p - u) @ mean,
                np.max(mean) - p @ mean,
                int(p.argmax() != u.argmax()),
                abs(p - u).sum() * 0.5,
                int(np.ptp(r["edge"], axis=0).max() > 0),
            ]
        )
    v = np.asarray(vals)
    pos, neg = v[:, 1] > 0, v[:, 2] > 0
    return {
        "n": len(vals),
        "options": sum(x["n_classes"] for x in data),
        "decisive": [int(pos.sum()), int(neg.sum())],
        "p_skip": v[:, 0].mean(),
        "p_decisive": [v[pos, 0].mean(), v[neg, 0].mean()],
        "top_skip": [int(v[pos, 3].sum()), int(v[neg, 3].sum())],
        "auc": auc(v[pos, 0], v[neg, 0]),
        "return": v[:, 4].mean(),
        "vs_reference": ci(v[:, 5]),
        "regret": v[:, 6].mean(),
        "changed": int(v[:, 7].sum()),
        "tv": v[:, 8].mean(),
        "graph_candidates": int(v[:, 9].sum()),
    }


def main(final):
    torch.set_num_threads(1)
    panel = list(rows())
    result = {
        "panel": digest(PANEL / "complete.json"),
        "available": len(panel),
        "roots": 1024,
        "reference": "pre51 except gain variants compared to corresponding actor without graph",
    }
    for h in HEROES:
        a = [r for r in panel if r["hero"] == h and valid(r["cls_kind"])]
        out = {"wins": int(sum(r["returns"][:, :, 0].sum() for r in a))}
        u = [r["logits"] for r in a]
        for key in ["pre51", "two51", "flat", "split"] + (
            ["tuned", "equal"] if final else []
        ):
            m = net(key)
            for gain in [0, 1, 4] if key in ("split", "tuned", "equal") else [1]:
                scores = [
                    v
                    for i in range(0, len(a), 48)
                    for v in score(m, key, a[i : i + 48], gain)
                ]
                if key == "pre51":
                    err = max(
                        float(abs(x - y).max()) for x, y in zip(u, scores, strict=True)
                    )
                    if err > 5e-4:
                        raise ValueError("actor mismatch")
                    out["error"] = err
                if gain == 0:
                    off = scores
                if gain == 1:
                    out[key] = metrics(a, scores, u)
                if key in ("split", "tuned", "equal") and gain:
                    out[key + str(gain) + "vs0"] = metrics(a, scores, off)
        result[h] = out
        print(
            h,
            [
                (
                    k,
                    round(v["auc"], 3),
                    v["changed"],
                    [round(x, 3) for x in v["p_decisive"]],
                )
                for k, v in out.items()
                if isinstance(v, dict)
            ],
            flush=True,
        )
    path = Path("results/graph52-audit.json") if final else BASE / "first.json"
    path.write_text(encode(result) + "\n")


if __name__ == "__main__":
    main("--first" not in sys.argv)
