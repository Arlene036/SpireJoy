"""Separate changes in card order, gate mass and actually moving toward returns."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g73_probe import summarize
from g81_gate import predict, sample
from g83_late import PANEL, SOURCE
from g83_train import SAVES, read_net
from g84_rank import observations, soft
from g84_transfer import contrast, late
from g85_panel import COUNT, ROOT, START
from g85_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest

PANEL_FILE = Path("results/graph85-panel.json")
PAIRS = [
    ("rank", "full"),
    ("rank", "flat"),
    ("rank", "strict"),
    ("late", "rank"),
    ("rank", "off"),
    ("boost", "rank"),
    ("off", "control"),
    ("off", "flat_raw"),
    ("off", "full_raw"),
    ("late_raw", "off"),
]


def panel(h):
    meta = json.loads(PANEL_FILE.read_text())
    if meta["source"]["actor"] != stamp("strict") or meta["source"]["code"] != digest(
        Path("g85_panel.py")
    ):
        raise ValueError("different continuation policy")
    data = []
    for s in range(START, START + COUNT):
        p = ROOT / f"{h}-{s}.json"
        r = json.loads(p.read_text())
        if r["source"] != meta["source"] or (h, s) != (r["hero"], r["opening"]):
            raise ValueError("different policy or menu")
        if r["status"] != "ok":
            continue
        snap = p.with_suffix(".npz")
        if digest(snap) != r["snapshot"]:
            raise ValueError("different snapshot")
        with np.load(snap, allow_pickle=False) as z:
            row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        if not np.array_equal(row["cls_kind"] == 17, r["take"]) or not np.allclose(
            row["logits"], r["scores"], atol=1e-5
        ):
            raise ValueError("wrong hand")
        data.append((r, row))
    if len(data) != meta["heroes"][h]["n"]:
        raise ValueError("censored menus")
    return data


def actor(k):
    a = ARMS[k.removesuffix("_raw")]
    n = read_net(folder(a))
    n.mode = a.mode
    n.edges.mul_(0 if k.endswith("_raw") else a.graph)
    return n


def validate(k):
    n = actor(k)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(211900000, 211900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: policy(n, b, e, "split")[0], rs)
            for t, rs in groups.items()
        },
    }


def held_gain(y, card):
    """Self consistency of the label, excluding the factual selection stream."""
    y = y[:, card]
    d = np.stack([soft(z) for z in y]) - 1 / y.shape[1]
    return {
        "fitted": float((d * y).sum(1).mean()),
        "transfer": float((d * y[::-1]).sum(1).mean()),
    }


def analyze(data, fresh):
    models = sorted({a for pair in PAIRS for a in pair} | {"win", "base"})
    pred = {k: predict(actor(k), data) for k in models}
    stats = {k: [] for k in models}
    shifts = {a + "-" + b: [] for a, b in PAIRS}
    signal = []
    for i, (r, row) in enumerate(data):
        cards = row["cls_kind"] == 17
        if fresh:
            v = np.asarray(r["returns"])
            y = v[:, :, :2].mean(2)
            means = v.mean(0)
            values = np.stack([y.mean(0), means[:, 1], means[:, 5], means[:, 0]], 1)
            expected = torch.tensor(r["scores"], dtype=torch.float64).softmax(0).numpy()
            if not np.allclose(pred["strict"][i], expected, atol=5e-6, rtol=0):
                raise ValueError("fresh menu parity")
            signal.append(held_gain(y, cards))
        else:
            values = r
        for k, v in pred.items():
            p = v[i]
            q = p[cards] / p[cards].sum()
            item = {
                "skip": float(p[~cards].sum()),
                "max": float(q.max()),
                "vs_uniform": float((q - 1 / len(q)) @ values[cards, 0]),
            }
            if fresh:
                item.update(observations(y, p, cards))
            stats[k].append(item)
        for a, b in PAIRS:
            diff = contrast(pred[a][i], pred[b][i], cards, values)
            if (
                a in ("rank", "boost")
                and b in ("off", "rank")
                and abs(diff["skip"]) > 2e-6
            ):
                raise ValueError("graph moved skip")
            x, z = stats[a][-1], stats[b][-1]
            diff["card_return"] = x["vs_uniform"] - z["vs_uniform"]
            for k in ("cards", "gate"):
                if fresh:
                    diff["order_" + k] = None if x[k] is None else x[k] - z[k]
            shifts[a + "-" + b].append(diff)
    return {
        "n": len(data),
        "policies": {k: summarize(v) for k, v in stats.items()},
        "changes": {k: summarize(v) for k, v in shifts.items()},
        "label": summarize(signal) if fresh else None,
    }


def history(data):
    out = {}
    for k in KEYS:
        out[k] = {}
        for step in SAVES:
            n = read_net(home(k) / f"step{step}")
            n.edges.zero_()
            rows = []
            for (r, _), p in zip(data, predict(n, data), strict=True):
                cards = np.array(r["take"])
                q = p[cards] / p[cards].sum()
                y = np.asarray(r["returns"])[:, :, :2].mean(2)
                rows.append(
                    {
                        "skip": float(p[~cards].sum()),
                        "conditional_gain": float(
                            (q - 1 / len(q)) @ y[:, cards].mean(0)
                        ),
                        "order": observations(y, p, cards)["cards"],
                    }
                )
            out[k][str(step)] = summarize(rows)
    return out


def main():
    torch.set_num_threads(1)
    ref = json.loads((PANEL / "manifest").read_text())
    if ref["draft"] != digest(SOURCE) or ref["code"] != digest(Path("g83_late.py")):
        raise ValueError("unverified second act")
    out = {
        "panel": digest(PANEL_FILE),
        "source": digest(Path(__file__)),
        "act2_source": digest(PANEL / "manifest"),
        "heroes": {},
        "parity": {k: validate(k) for k in ARMS},
    }
    for h in HEROES:
        data = panel(h)
        out["heroes"][h] = {
            "fresh": analyze(data, True),
            "history": history(data),
            "second": analyze(list(late(h, ref)), False),
        }
    Path("results/graph85-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
