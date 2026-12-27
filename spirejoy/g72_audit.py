"""Offline parity, matched conditional graph effects, and stopping behavior."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g57_validate import check
from g62_panel import rows
from g65_validate import sample
from g68_audit import load
from g69_policy import policy
from g71_audit import study
from g72_play import ARMS, PRE, folder, settings, stamp
from v8_collect import digest


def validate(k, net):
    cfg = ARMS[k]
    net.edges.mul_(cfg.graph)
    groups = {"combat": [], "other": [], "draft": []}
    for h in HEROES:
        for s in range(184900000, 184900006):
            for tag, r in sample(k, h, s, run=settings):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            name: check(lambda b, e: policy(net, b, e, "split")[0], rs)
            for name, rs in groups.items()
        },
    }


def main():
    torch.set_num_threads(1)
    evidence = {
        "source": digest(Path(__file__)),
        "panel": digest(Path("runs/g62/hold/complete.json")),
        "parity": {k: validate(k, load(folder(a))) for k, a in ARMS.items()},
    }
    models = {
        k: load(folder(ARMS[k]))
        for k in ("full", "base", "bare", "spread", "free", "gate", "rank", "bridge")
    }
    models["prebare"] = load(Path(f"runs/g66/bare/step{PRE}"))
    data = [
        r
        for r in rows("hold")
        if r["kind"] in ("draft", "late")
        and np.count_nonzero(r["cls_kind"] == 18) == 1
        and (r["cls_kind"] == 17).any()
        and np.isin(r["cls_kind"], [17, 18]).all()
    ]
    evidence["fixed"] = {}
    evidence["diagnostic_code"] = digest(Path("g71_audit.py"))
    for h in HEROES:
        for kind in ("draft", "late"):
            items = [r for r in data if r["hero"] == h and r["kind"] == kind]
            for variant in ("full", "spread", "rank", "gate", "free", "bridge"):
                # Reuse the reference-panel analysis. "terminal" always denotes
                # the spread comparator, "full" is the policy currently tested.
                out = study(
                    items,
                    {
                        m: models[v]
                        for m, v in (
                            ("base", "base"),
                            ("bare", "bare"),
                            ("prebare", "prebare"),
                            ("full", variant),
                            ("terminal", "spread"),
                        )
                    },
                )
                evidence["fixed"].setdefault(variant, {}).setdefault(h, {})[kind] = out
    Path("results/graph72-audit.json").write_text(encode(evidence) + "\n")


if __name__ == "__main__":
    main()
