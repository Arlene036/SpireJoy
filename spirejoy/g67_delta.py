"""Fixed, previously collected all-action forks. Split search from neural choice.

This estimates a single change of action, under the panel's frozen continuation
policy. It is not a replay under the new decision rule for all future steps.
"""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_audit import infer
from g55_bank import FIELDS
from g57_context import soft
from g62_panel import folder, rows
from g65_panel import paired
from g67_audit import load, locations
from v8_collect import digest

PAIRS = (
    ("search", "uniform"),
    ("full", "search"),
    ("full", "base"),
    ("full", "free"),
    ("full", "joint"),
    ("full", "neural"),
)


def study(data, nets):
    raw = {key: infer(net, data, "off") for key, net in nets.items()}
    states = []
    for i, r in enumerate(data):
        offset = np.asarray(r["bonus"], float)
        q = np.asarray(r["returns"], float).mean(0)
        if q.shape != (len(offset), len(FIELDS)):
            raise ValueError("fork mismatch")
        probs = {key: soft(z[i].astype(float) + offset) for key, z in raw.items()}
        probs.update(
            search=soft(offset),
            uniform=soft(offset * 0),
            neural=soft(raw["full"][i].astype(float)),
        )
        items = {}
        for a, b in PAIRS:
            diff = probs[a] - probs[b]
            changes = diff @ q
            items[a + "-" + b] = {
                **{
                    k: float(changes[FIELDS.index(k)])
                    for k in ("joy", "clear1", "clear3", "boss")
                },
                "flip": float(probs[a].argmax() != probs[b].argmax()),
                "tv": float(np.abs(diff).sum() / 2),
            }
        states.append(items)
    if not states:
        return {"menus": 0}
    return {
        "menus": len(states),
        "actions": sum(r["n_classes"] for r in data),
        "contrasts": {
            key: {m: paired([o[key][m] for o in states]) for m in stats}
            for key, stats in states[0].items()
        },
    }


def main():
    torch.set_num_threads(1)
    src = {
        k: p for k, p in locations().items() if k in ("full", "joint", "free", "base")
    }
    nets = {k: load(p) for k, p in src.items()}
    games = [r for r in rows("hold") if r["kind"] in ("combat", "cb_late")]
    out = {
        "panel": digest(folder("hold") / "complete.json"),
        "source": digest(Path(__file__)),
        "models": {k: digest(p / "scratch.pt") for k, p in src.items()},
    }
    for h in HEROES:
        out[h] = {
            k: study([r for r in games if r["hero"] == h and r["kind"] == k], nets)
            for k in ("combat", "cb_late")
        }
        print(h, [v["menus"] for v in out[h].values()])
    Path("results/graph67-delta.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
