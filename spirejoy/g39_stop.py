"""Evaluate all three random-restart policies on the same menus from the parent."""

import json

import numpy as np
import torch

from g26_eval import HEROES, identity
from g33_fixed import interval
from g38_measure import sensitivity
from g39_design import OUT
from g39_fixed import readout
from g39_menus import lock
from g39_model import Context
from g39_report import save
from g39_restart import NEW


def report():
    torch.set_num_threads(1)
    data = json.loads((OUT / "panel.json").read_text())
    meta = lock()
    if any(data[k] != v for k, v in meta.items()):
        raise ValueError("wrong panel")
    result = {"panel": meta}
    for h in HEROES:
        ms = [m for m in data[h] if any(c[0] == 18 for c in m["opts"])]
        scores = {}
        for k, path in NEW.items():
            net = Context(False)
            weights = torch.load(
                path / "scratch.pt", map_location="cpu", weights_only=True
            )
            net.load_state_dict(dict(weights, link=torch.zeros_like(net.link)))
            runs = readout(net.eval(), ms, False)
            stats = sensitivity(ms, runs)
            scores[k] = np.array([r[1]["skip"] for r in runs])
            result.setdefault(h, {})[k] = {"checkpoint": identity(path), "probe": stats}
        result[h]["skip_change"] = interval(scores["two39"] - scores["joy39"])
        print(h, result[h]["skip_change"])
    save("-stop", result)


if __name__ == "__main__":
    report()
