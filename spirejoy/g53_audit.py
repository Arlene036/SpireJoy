"""Within-menu evidence for map value and directed graph use. Never refit on panels."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g52_audit import ci, metrics
from g52_panel import PANEL
from g52_panel import rows as offers
from g52_ppo import Policy
from g52_train import soft, start, valid
from g53_data import rows
from g53_nav import counts
from g53_play import BASE, validated
from v8_collect import digest


def rotate(edge, kind):
    e = edge.clone()
    for k, v in enumerate(kind):
        card = v == 17
        e[k, card] = edge[k, card].roll(1, 0)
    return e


def load(key):
    validated(key)
    m = Policy(True)
    m.load_state_dict(torch.load(BASE / key / "scratch.pt", weights_only=True))
    if m.edges.count_nonzero() or bool(m.link.count_nonzero()) != (key == "edge"):
        raise ValueError("unexpected graph path")
    return m.eval()


@torch.no_grad()
def infer(net, data, key):
    out = []
    for i in range(0, len(data), 48):
        part = data[i : i + 48]
        b, e, _, mask = batch(part)
        if key == "rotate":
            e = rotate(e, b.cls_kind)
        if key == "off":
            e.zero_()
        if key == "gain":
            e.mul_(4)
        z = net(b, e)
        out.extend(a[v].numpy() for a, v in zip(z, mask, strict=True))
    return out


def route(data):
    ref = [v["logits"] for v in data]
    net, _ = start()
    raw = infer(net.eval(), data, "base")
    err = max(float(abs(x - y).max()) for x, y in zip(raw, ref, strict=True))
    if err > 5e-4:
        raise ValueError(("wrong reference", err))
    out = dict(counts(data), error=err)
    for key in ("terminal", "progress"):
        values = []
        for r, z, u in zip(data, infer(load(key), data, key), ref, strict=True):
            q = r["returns"]
            p, v = soft(z.astype(float)), soft(u.astype(float))
            diff = p - v
            values.append(
                [
                    int(p.argmax() != v.argmax()),
                    abs(diff).sum() / 2,
                    diff @ q[:, :, 1].mean(0),
                    diff @ (q[:, :, 3] > 0).mean(0),
                    diff @ q[:, :, 4].mean(0),
                ]
            )
        a = np.array(values)
        out[key] = {
            "changed": int(a[:, 0].sum()),
            "tv": float(a[:, 1].mean()),
            "delta_J": ci(a[:, 2]),
            "delta_act1": ci(a[:, 3]),
            "delta_floor": ci(a[:, 4]),
        }
    return out


def draft(data):
    models = {k: load(k) for k in ("plain", "edge")}
    pred = {
        k: infer(models.get(k, models["edge"]), data, k)
        for k in ("plain", "off", "edge", "gain", "rotate")
    }
    if any(
        np.any(x != y)
        for x, y in zip(
            pred["plain"], infer(models["plain"], data, "rotate"), strict=True
        )
    ):
        raise ValueError("graph still affects the control")
    pairs = [
        ("edge", "off"),
        ("gain", "off"),
        ("edge", "rotate"),
        ("edge", "plain"),
        ("off", "plain"),
    ]
    return {a + "-" + b: metrics(data, pred[a], pred[b]) for a, b in pairs}


def transfer(q):
    """Pick on all except one continuation stream and test on the held-out stream."""
    if q.ndim != 2 or min(q.shape) < 2 or not np.isfinite(q).all():
        raise ValueError("need several streams and legal actions")
    found = []
    for i, test in enumerate(q):
        fit = np.delete(q, i, axis=0).mean(0)
        best = fit == fit.max()
        found.append((fit[best].mean() - fit.mean(), test[best].mean() - test.mean()))
    return np.mean(found, axis=0)


def stability(data, progress=False):
    values = []
    for r in data:
        v = r["returns"]
        score = (v[..., 0] + v[..., 1]) / 2
        if progress:
            score = score + 0.25 * v[..., 3] + 0.015 * v[..., 4]
        values.append(transfer(score))
    a = np.array(values)
    return {"menus": len(data), "in_sample": ci(a[:, 0]), "held_out": ci(a[:, 1])}


def main():
    torch.set_num_threads(1)
    maps = list(rows("panel"))
    cards = [r for r in offers() if valid(r["cls_kind"])]
    result = {
        "panel_map": digest(BASE / "panel/complete.json"),
        "panel_cards": digest(PANEL / "complete.json"),
    }
    for h in HEROES:
        result[h] = {
            "map": route([r for r in maps if r["hero"] == h]),
            "draft": draft([r for r in cards if r["hero"] == h]),
        }
        nav = [r for r in maps if r["hero"] == h]
        result[h]["stability"] = {
            "map": stability(nav),
            "map_progress": stability(nav, True),
            "draft": stability([r for r in cards if r["hero"] == h]),
        }
        print(h, result[h]["stability"], flush=True)
        for k, v in result[h]["draft"].items():
            print(k, v["n"], v["changed"], v["tv"], v["vs_reference"], flush=True)
    Path("results/graph53-panel.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
