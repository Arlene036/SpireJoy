"""Vary the graph coefficient during the last draft fit and test without reranking."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g120_fit import conflict, estimates
from g120_train import distribution, per_stream, replay
from g124_bank import BASE, rows
from g124_play import ARMS, folder
from g124_train import DRAFT_STEPS, PARENT, targets
from v8_collect import digest

OUT = Path("results/graph124-learning.json")


@torch.no_grad()
def recalculate(net, items):
    """The label is a full sweep, so changing the prior requires no importance ratio."""
    data = []
    for i in range(0, len(items), 32):
        subset = items[i : i + 32]
        logp, mask, _, scores = distribution(net, subset)
        for r, z, m, u in zip(subset, logp, mask, scores, strict=True):
            data.append(
                {**r, "logits": u[m].numpy(), "prob": z[m].double().exp().numpy()}
            )
    return data


def fit(items, dose):
    net = read_net(PARENT)
    net.edges.mul_(dose)
    train = targets(net, recalculate(net, items), "late")
    for i in range(DRAFT_STEPS):
        train.step(net, i)
    return net


def delta(values, p, q):
    shifts = []
    for y, a, b in zip(values, p, q, strict=True):
        if abs((a - b).sum()) > 1e-5:
            raise ValueError("probability mismatch")
        shifts.append(
            [y @ (b - a), abs(b - a).sum() / 2, int(a.argmax() != b.argmax())]
        )
    return {
        k: paired(x)
        for k, x in zip(
            ("utility", "tv", "flips"), zip(*shifts, strict=True), strict=True
        )
    }


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    items = list(rows("train"))
    data = list(rows("hold"))
    models = {i: fit(items, i) for i in (0, 1, 4)}
    ref = read_net(folder(ARMS["build_only"]))
    doc = {
        "source": digest(Path(__file__)),
        "input": {k: digest(BASE / k / "complete.json") for k in ("train", "hold")},
    }
    with torch.no_grad():
        par = read_net(PARENT)
        for h in HEROES:
            part = [r for r in data if r["hero"] == h]
            outcomes = [per_stream(r["results"]).mean(0) for r in part]
            p = replay(models[1], part)[0]
            err = max(
                float(np.abs(a - b).max())
                for a, b in zip(p, replay(ref, part)[0], strict=True)
            )
            if err > 5e-4:
                raise ValueError(("recomputed prior does not match logged policy", err))
            shifts = {}
            by_weight = {}
            for weight in (0, 1, 4):
                pred = {}
                for d, m in models.items():
                    m.edges.copy_(par.edges * weight)
                    pred[d] = replay(m, part)[0]
                by_weight[weight] = pred
                shifts[str(weight)] = {
                    f"{b}-{a}": delta(outcomes, pred[a], pred[b])
                    for a, b in ((0, 1), (1, 4), (0, 4))
                }
            directions = {}
            for d in (1, 4):
                pairs = []
                for i, r in enumerate(part):
                    v = conflict(
                        r["cls_kind"] == 17,
                        by_weight[1][0][i],
                        by_weight[1][d][i],
                        by_weight[0][0][i],
                        by_weight[0][d][i],
                        outcomes[i],
                    )
                    if v is not None:
                        pairs.append(v)
                directions[str(d)] = estimates(pairs)
            doc[h] = {
                "n": len(part),
                "error": err,
                "inference": shifts,
                "directions": directions,
            }
            for d, m in models.items():
                m.edges.copy_(par.edges * d)
    return doc


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
