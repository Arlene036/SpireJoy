"""Measure ordinal generalization before and after search and graph offsets."""

from pathlib import Path

import numpy as np
import torch

import g120_bank
import g121_bank
from g26_eval import HEROES, encode
from g26_model import batch
from g69_policy import policy
from g76_train import read_net
from g120_fit import conflict, estimates
from g120_train import per_stream, replay
from g121_late import ARMS, folder
from g121_train import OUT as TRAIN
from g121_train import pairs
from v8_collect import digest

OUT = Path("results/graph121-fit.json")
KEYS = ("parent", "kl", "joint", "finals")


@torch.no_grad()
def predict(k, group, enabled=True):
    net = read_net(folder(ARMS[k]))
    if not enabled:
        net.edges.zero_()
    ps = replay(net, group, k == "parent" and enabled)[0]
    raw = []
    for i in range(0, len(group), 32):
        b, e, _, m = batch(group[i : i + 32])
        v = policy(net, b, e, "split")[1]
        raw.extend(z[ok].double().numpy() for z, ok in zip(v, m, strict=True))
    return ps, raw


def measure(z, p, w, y):
    def metric(x):
        d = x[:, None] - x[None, :]
        return float((w * ((d > 0) + 0.5 * (d == 0))).sum())

    return {
        "raw": metric(z),
        "used": metric(p),
        "loss": float((w * np.logaddexp(0, z[None, :] - z[:, None])).sum()),
        "score": float(p @ y),
    }


def report():
    doc = {"code": digest(Path(__file__)), "training": digest(TRAIN)}
    for part, bank in (("train", g120_bank), ("fresh", g121_bank)):
        doc[part] = {}
        data = list(bank.rows(part))
        for kind in bank.KINDS:
            group = [r for r in data if r["dtype"] == kind]
            results = {k: predict(k, group) for k in KEYS}
            if kind == 10:
                bare = predict("parent", group, False)[0]
                post = predict("joint", group, False)[0]
            for h in HEROES:
                order = []
                shifts = []
                n = 0
                for i, r in enumerate(group):
                    if r["hero"] != h:
                        continue
                    n += 1
                    s = per_stream(r["results"])
                    y = s.mean(0)
                    w = pairs(s)
                    if w.sum() > 0:
                        m = {
                            k: measure(z[i], p[i], w, y)
                            for k, (p, z) in results.items()
                        }
                        one = {
                            k + "/" + name: v
                            for k, row in m.items()
                            for name, v in row.items()
                        }
                        for a, b in (
                            ("joint", "kl"),
                            ("joint", "parent"),
                            ("finals", "joint"),
                        ):
                            one.update(
                                {a + "-" + b + "/" + u: m[a][u] - m[b][u] for u in m[a]}
                            )
                        order.append(one)
                    if kind == 10:
                        q = conflict(
                            r["cls_kind"] == 17,
                            results["parent"][0][i],
                            results["joint"][0][i],
                            bare[i],
                            post[i],
                            y,
                        )
                        if q:
                            shifts.append(q)
                doc[part][f"{h}/{kind}"] = {
                    "n": n,
                    "order": estimates(order),
                    "graph": estimates(shifts),
                }
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.write_text(encode(report()) + "\n")
