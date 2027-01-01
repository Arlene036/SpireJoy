"""Intervene on one full reward menu, then use paired autonomous continuations."""

from pathlib import Path

import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g120_train import per_stream, replay
from g123_transfer import describe
from g124_bank import BASE, FIELDS, rows
from g124_play import ARMS, folder
from g124_train import with_return
from v8_collect import digest

OUT = Path("results/graph124-transfer.json")


def evaluate(data, p, q):
    result = describe(data, p, q)
    for metric in ("L", "late", "late_score"):
        values = []
        for r, u, v in zip(data, p, q, strict=True):
            y = (
                per_stream(with_return(r, "late")["results"])
                if metric == "late_score"
                else r["results"][:, :, FIELDS.index(metric)]
            )
            values.append(float(y.mean(0) @ (v - u)))
        result["changes"][metric] = paired(values)
    return result


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    models = {k: read_net(folder(ARMS[k])) for k in ("parent", "standard", "joint")}
    out = {"code": digest(Path(__file__))}
    for part in ("train", "hold"):
        data = list(rows(part))
        out[part] = {"data": digest(BASE / part / "complete.json")}
        for h in HEROES:
            sub = [r for r in data if r["hero"] == h]
            if len({r["opening"] for r in sub}) != len(sub):
                raise ValueError("duplicate menu")
            probs = {k: replay(m, sub, k == "parent")[0] for k, m in models.items()}
            out[part][h] = {
                a + "-" + b: evaluate(sub, probs[b], probs[a])
                for a, b in (
                    ("joint", "parent"),
                    ("standard", "parent"),
                    ("joint", "standard"),
                )
            }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
