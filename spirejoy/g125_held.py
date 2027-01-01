"""Frozen-menu contrasts isolate learned preference, graph reranking and observed outcomes."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g76_train import read_net
from g120_fit import conflict, estimates
from g120_train import replay
from g124_bank import BASE, FIELDS, rows
from g125_collect import SEEDS
from g125_play import ARMS, NEW, TEST, folder
from g125_train import survival
from v8_collect import digest

ACTORS = ("parent", *NEW)
OUT = Path("results/graph125-held.json")


def metrics(r, p):
    y = survival(r["results"]).mean(0)
    joy = r["results"][:, :, FIELDS.index("J")].mean(0)
    cells = {}
    for a, b in (
        ("joint", "joint0"),
        ("joint4", "joint"),
        ("joint", "survival"),
        ("joint0", "survival0"),
        ("survival", "parent"),
        ("joint", "parent"),
        ("joint0", "parent0"),
    ):
        v = p[a] - p[b]
        prefix = a + "-" + b + "/"
        cells[prefix + "flip"] = float(p[a].argmax() != p[b].argmax())
        cells[prefix + "tv"] = float(abs(v).sum() / 2)
        cells[prefix + "survival"] = float(v @ y)
        cells[prefix + "joy"] = float(v @ joy)
    card = r["cls_kind"] == 17
    changes = {}
    for k in NEW:
        if not np.allclose(p[k][~card], p[k + "0"][~card], atol=1e-6):
            raise ValueError("graph shifted skip")
        changes[k] = conflict(card, p["parent"], p[k], p["parent0"], p[k + "0"], y)
    return cells, changes


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    data = list(rows("hold"))
    openings = {(r["hero"], r["opening"]) for r in data}
    if len(openings) != len(data) or any(s in SEEDS + TEST for _, s in openings):
        raise ValueError("non-independent menus")
    out = {
        "data": digest(BASE / "hold/complete.json"),
        "models": {},
        "code": digest(Path(__file__)),
        "heroes": {},
    }
    probs = {}
    for k in ACTORS:
        src = folder(ARMS[k])
        out["models"][k] = digest(src / "scratch.pt")
        for scale in [1, 0, 4] if k == "joint" else [1, 0]:
            net = read_net(src)
            net.edges.mul_(scale)
            key = k + ("" if scale == 1 else str(scale))
            probs[key] = replay(net, data, key == "parent")[0]
    for h in HEROES:
        all_rows = []
        active = {a: [] for a in NEW}
        for i, r in enumerate(data):
            if r["hero"] != h:
                continue
            values, changes = metrics(r, {k: x[i] for k, x in probs.items()})
            all_rows.append(values)
            for k, m in changes.items():
                if m is not None:
                    active[k].append(m)
        out["heroes"][h] = {
            "all": estimates(all_rows),
            "active": {k: estimates(m) for k, m in active.items()},
        }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
