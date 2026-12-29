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
from g83_train import SAVES, read_net
from g84_rank import observations
from g84_transfer import contrast
from g86_fights import PANEL
from g86_fights import ROOT as FIGHTS
from g86_panel import COUNT, ROOT, START
from g86_picks import PAIRS
from g86_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest

PANEL_FILE = Path("results/graph86-panel.json")


def panel(h):
    meta = json.loads(PANEL_FILE.read_text())
    if meta["source"]["actor"] != stamp("rank") or meta["source"]["code"] != digest(
        Path("g86_panel.py")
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
        for s in range(213900000, 213900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: policy(n, b, e, "split")[0], rs)
            for t, rs in groups.items()
        },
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
                g = np.asarray(r["bias"])[cards]
                rows.append(
                    {
                        "graph_gap": float((q - 1 / len(q)) @ g)
                        if np.ptp(g) > 1e-6
                        else None,
                        "agrees": float(g[q.argmax()] == g.max())
                        if np.ptp(g) > 1e-6
                        else None,
                        "skip": float(p[~cards].sum()),
                        "conditional_gain": float(
                            (q - 1 / len(q)) @ y[:, cards].mean(0)
                        ),
                        "order": observations(y, p, cards)["cards"],
                    }
                )
            out[k][str(step)] = summarize(rows)
    return out


def analyze(data):
    pred = {k: predict(actor(k), data) for k in ARMS}
    shifts = {a + "-" + b: [] for a, b in PAIRS}
    for i, (row, r) in enumerate(data):
        cards = r["cls_kind"] == 17
        expected = torch.tensor(row["scores"], dtype=torch.float64).softmax(0).numpy()
        if not np.allclose(pred["rank"][i], expected, atol=5e-6, rtol=0):
            raise ValueError("fresh menu parity")
        v = np.asarray(row["returns"]).mean(0)
        y = np.stack([v[:, :2].mean(1), v[:, 1], v[:, 2], v[:, 0]], 1)
        for a, b in PAIRS:
            p, q = pred[a][i], pred[b][i]
            gap = contrast(p, q, cards, y)
            if (a, b) in (("full", "off"), ("boost", "full")) and abs(
                gap["skip"]
            ) > 2e-6:
                raise ValueError("graph affected skip")
            gap.update(
                has_graph=int(np.ptp(np.array(row["bias"])[cards]) > 1e-6),
                next_changed=int(np.ptp(y[:, 2]) > 0),
                boss=float((p - q) @ v[:, 5]),
                next_three=float((p - q) @ v[:, 4]),
            )
            shifts[a + "-" + b].append(gap)
    return {"n": len(data), "changes": {k: summarize(v) for k, v in shifts.items()}}


def battles(root):
    data = []
    for m in root["valid"]:
        p = FIGHTS / m["file"]
        if digest(p) != m["hash"]:
            raise ValueError("changed combat snapshot")
        with np.load(p, allow_pickle=False) as z:
            r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        y = r.pop("returns")
        if y.shape != (2, m["options"], 6) or not r["is_combat"]:
            raise ValueError("wrong combat hand")
        data.append((y, r))
    if not data:
        raise ValueError("no valid probes")
    # One choice only, subsequent search and play are Rank's for all models.
    keys = ["full", "binary", "rank", "wide", "fight", "base"]
    pred = {k: predict(actor(k), data) for k in keys}
    shifts = {a + "-" + b: [] for a, b in PAIRS if a in keys and b in keys}
    for i, (trial, r) in enumerate(data):
        if not np.allclose(
            pred["rank"][i],
            torch.tensor(r["logits"]).softmax(0).numpy(),
            rtol=0,
            atol=5e-6,
        ):
            raise ValueError("reference changed")
        for a, b in PAIRS:
            if a not in keys or b not in keys:
                continue
            p, q = pred[a][i], pred[b][i]
            y = trial.mean(0)
            value = (p - q) @ y
            shifts[a + "-" + b].append(
                {
                    "changed": int(p.argmax() != q.argmax()),
                    "tv": float(abs(p - q).sum() / 2),
                    "fight": float(value[0]),
                    "joy": float(value[1]),
                    "win": float(value[-1]),
                    "live": int(np.ptp(y[:, 0]) > 0),
                    "greedy": float(y[p.argmax(), 0] - y[q.argmax(), 0]),
                    "clear_a": float(p @ y[:, 0]),
                    "clear_b": float(q @ y[:, 0]),
                }
            )
    return {
        "n": len(data),
        "options": sum(len(r["logits"]) for _, r in data),
        "changes": {k: summarize(v) for k, v in shifts.items()},
    }


def main():
    torch.set_num_threads(1)
    ref = json.loads(PANEL.read_text())
    if ref["actor"] != stamp("rank") or ref["code"] != digest(Path("g86_fights.py")):
        raise ValueError("changed combat cohort")
    out = {
        "panel": digest(PANEL_FILE),
        "fights": digest(PANEL),
        "source": digest(Path(__file__)),
        "heroes": {},
        "parity": {k: validate(k) for k in ARMS},
    }
    elite = Path("results/graph86-elite.json")
    out["elite"] = digest(elite)
    extra = json.loads(elite.read_text())
    if extra["actor"] != ref["actor"] or extra["fights"] != out["fights"]:
        raise ValueError("wrong supplementary comparison")
    for h in HEROES:
        data = panel(h)
        out["heroes"][h] = {
            "fresh": analyze(data),
            "elite": battles({"valid": extra["heroes"][h]["sample"]}),
            "history": history(data),
            "battles": {a: battles(root) for a, root in ref["heroes"][h].items()},
        }
    Path("results/graph86-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
