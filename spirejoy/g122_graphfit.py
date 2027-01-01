"""Separate inference reranking from changes to the unassisted card scores."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g76_train import read_net
from g120_fit import conflict, estimates
from g120_train import per_stream, replay
from g121_bank import rows
from g122_suite import ARMS, folder
from v8_collect import digest

OUT = Path("results/graph122-graphfit.json")


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    menus = [r for r in rows("fresh") if r["dtype"] == 10]
    doc = {
        "code": digest(Path(__file__)),
        "data": digest(Path("results/graph121-proof.json")),
        "models": {},
        "stats": {},
    }
    all_probs = {}
    for k in ("parent", "bare", "joint", "off", "boost", "combat_only", "build_only"):
        cfg = ARMS[k if k != "bare" else "parent"]
        path = folder(cfg)
        doc["models"][k] = digest(path / "scratch.pt")
        net = read_net(path)
        net.edges.mul_(cfg.graph if k != "bare" else 0)
        all_probs[k] = replay(net, menus, k == "parent")[0]
    for h in HEROES:
        shifts = []
        changes = []
        for i, r in enumerate(menus):
            if r["hero"] != h:
                continue
            p = {k: v[i] for k, v in all_probs.items()}
            card = r["cls_kind"] == 17
            if not np.allclose(p["parent"], p["combat_only"]) or not np.allclose(
                p["build_only"], p["joint"]
            ):
                raise ValueError("combat update changed draft")
            if not all(
                np.allclose(p[k][~card], p["joint"][~card], atol=1e-6)
                for k in ("off", "boost")
            ):
                raise ValueError("skip changed")
            y = per_stream(r["results"]).mean(axis=0)
            s = conflict(card, p["parent"], p["joint"], p["bare"], p["off"], y)
            if s:
                shifts.append(s)
            m = {}
            for a, b in (
                ("joint", "off"),
                ("boost", "joint"),
                ("joint", "parent"),
                ("off", "bare"),
            ):
                v = p[a] - p[b]
                name = a + "-" + b
                m[name + "/flips"] = float(p[a].argmax() != p[b].argmax())
                m[name + "/tv"] = float(abs(v).sum() / 2)
                m[name + "/delta"] = float(v @ y)
            changes.append(m)
        doc["stats"][h] = {"all": estimates(changes), "active": estimates(shifts)}
    return doc


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
