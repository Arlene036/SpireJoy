"""Compare actors at independent Act 1 and Act 2 decisions using a common follow-up."""

from pathlib import Path

import numpy as np
import torch

import g127_panel as panel
from g26_eval import HEROES, encode
from g76_train import read_net
from g120_fit import estimates
from g120_train import replay
from g127_play import ARMS, folder
from g127_return import per_stream
from g127_signal import replay as project
from v8_collect import digest

OUT = Path("results/graph127-transfer.json")
PAIRS = (
    ("joint", "joint0"),
    ("joint4", "joint"),
    ("joint", "parent"),
    ("joint0", "parent0"),
    ("joint", "legacy"),
    ("joint", "survival"),
    ("survival", "legacy"),
)


def one(r, p):
    cells = {}
    v = per_stream(r["results"]).mean(0)
    y = r["results"].mean(0)
    for a, b in PAIRS:
        diff = p[a] - p[b]
        prefix = a + "-" + b + "/"
        cells[prefix + "flip"] = int(p[a].argmax() != p[b].argmax())
        cells[prefix + "tv"] = float(abs(diff).sum() / 2)
        for name, u in zip(
            ("progress", "joint", "next", "pass", "win"),
            (v[:, 0], v[:, 1], y[:, 0], y[:, 7], y[:, 6]),
            strict=True,
        ):
            cells[prefix + name] = float(diff @ u)
    return cells


@torch.no_grad()
def score():
    torch.set_num_threads(1)
    out = {
        "source": {
            k: digest(Path(k))
            for k in (
                "g127_transfer.py",
                "g127_signal.py",
                "g127_return.py",
                "g120_train.py",
                "g120_fit.py",
                "g127_panel.py",
            )
        },
        "weights": {},
    }
    seen = set()
    for part in ("act1", "act2"):
        menus = list(panel.rows(part))
        mark = panel.BASE / part / "complete.json"
        out["source"][str(mark)] = digest(mark)
        keys = {(r["hero"], r["opening"]) for r in menus}
        if seen & keys or len(keys) != len(menus):
            raise ValueError("duplicate")
        seen.update(keys)
        out[part] = {
            "options": sum(int(r["n_classes"]) for r in menus),
            "menus": len(menus),
        }
        probs = {}
        for k in ("parent", "legacy", "joint", "survival"):
            src = folder(ARMS[k])
            out["weights"][k] = digest(src / "scratch.pt")
            for scale in (
                [0, 1, 4] if k == "joint" else [0, 1] if k == "parent" else [1]
            ):
                net = read_net(src)
                w = net.edges.numpy().copy()
                net.edges.mul_(scale)
                name = k + ("" if scale == 1 else str(scale))
                probs[name], err = replay(net, menus, k == "parent" and scale == 1)
                if k == "parent":
                    for r, p in zip(menus, probs[name], strict=True):
                        expected = project(
                            r["logits"].astype(float),
                            np.array(r["edge"]) @ w,
                            r["cls_kind"] == 17,
                        )[scale]
                        if max(abs(p - expected)) > 5e-4:
                            raise ValueError("graph scale mismatch")
                    if scale == 1:
                        out[part]["max_error"] = err
        for h in HEROES:
            samples = [
                one(r, {k: v[i] for k, v in probs.items()})
                for i, r in enumerate(menus)
                if r["hero"] == h
            ]
            out[part][h] = estimates(samples)
    return out


if __name__ == "__main__":
    OUT.write_text(encode(score()) + "\n")
