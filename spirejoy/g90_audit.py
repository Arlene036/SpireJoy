"""Separate changes in card order, gate mass and actually moving toward returns."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g73_probe import summarize
from g81_gate import predict
from g83_train import SAVES, read_net
from g84_rank import observations
from g84_transfer import contrast
from g88_ablate import zero_head
from g89_audit import PANEL_FILE, panel
from g89_audit import actor as reference_actor
from g89_audit import sample as reference_sample
from g90_picks import PAIRS
from g90_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest


def sample(k, h, s, run=settings):
    return reference_sample(k, h, s, run)


def actor(k):
    if k == "middle":
        from g88_audit import actor as old_actor

        return old_actor(k)
    a = ARMS[k.removesuffix("_raw")]
    n = read_net(folder(a))
    n.mode = a.mode
    n.edges.mul_(0 if k.endswith("_raw") else a.graph)
    return zero_head(n) if k == "search" else n


def validate(k):
    n = actor(k)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(221900000, 221900006):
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
    ref = predict(reference_actor("dense"), data)
    for i, (row, r) in enumerate(data):
        cards = r["cls_kind"] == 17
        expected = torch.tensor(row["scores"], dtype=torch.float64).softmax(0).numpy()
        if not np.allclose(ref[i], expected, atol=5e-6, rtol=0):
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


def main():
    torch.set_num_threads(1)
    out = {
        "panel": digest(PANEL_FILE),
        "source": digest(Path(__file__)),
        "heroes": {},
        "parity": {k: validate(k) for k in ARMS},
    }
    for h in HEROES:
        data = panel(h)
        out["heroes"][h] = {
            "fresh": analyze(data),
            "history": history(data),
        }
    Path("results/graph90-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
