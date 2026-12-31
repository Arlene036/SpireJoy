"""Post-training checks on fixed menus. No updates or new policy selection."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g118_train import teacher
from g120_bank import KINDS, rows
from g120_play import ARMS, folder
from g120_train import OUT as TRAIN
from g120_train import per_stream, replay, value
from v8_collect import digest

OUT = Path("results/graph120-fit.json")


def cost(q, p):
    return float(q @ (np.log(np.maximum(1e-35, q)) - np.log(np.maximum(1e-35, p))))


def compare(q, old, new):
    a, b = cost(q, old), cost(q, new)
    return {
        "kl_before": a,
        "kl_after": b,
        "improvement": a - b,
        "better": float(a > b + 1e-8),
    }


def conflict(mask, p, q, bare, post, y):
    """One vote per menu. Condition on unequal graph effects between cards."""
    i, j = np.triu_indices(len(mask), 1)
    cards = mask[i] & mask[j]

    def diff(x):
        return np.log(np.maximum(x[i], 1e-35)) - np.log(np.maximum(x[j], 1e-35))

    prior = diff(p) - diff(bare)
    later = diff(q) - diff(post)
    pts = cards & (abs(prior) > 1e-4)
    if not pts.any():
        return None
    if not np.allclose(prior[pts], later[pts], atol=1e-4):
        raise ValueError("graph contribution changed")

    def signed(x):
        return np.sign(prior[pts]) * x[pts]

    u, v = (signed(diff(x)) for x in (bare, post))
    change = v - u
    return {
        "pairs": len(u),
        "opposed_before": float((u < 0).mean()),
        "opposed_after": float((v < 0).mean()),
        "reinforce": float((change > 1e-5).mean()),
        "counter": float((change < -1e-5).mean()),
        "learning_shift": float(change.mean()),
        "graph_gap": float(abs(prior[pts]).mean()),
        "empirical_gap": float(signed(y[i] - y[j]).mean()),
        "bare_delta": float((post - bare) @ y),
        "graph_old": float((p - bare) @ y),
        "graph_new": float((q - post) @ y),
        "top_old": float(p.argmax() != bare.argmax()),
        "top_new": float(q.argmax() != post.argmax()),
    }


def estimates(samples):
    return (
        {
            "menus": len(samples),
            "metrics": {k: paired([s[k] for s in samples]) for k in samples[0]},
        }
        if samples
        else {"menus": 0, "metrics": {}}
    )


def report():
    d = {"code": digest(Path(__file__)), "inputs": digest(TRAIN)}
    tau = json.loads(TRAIN.read_text())["actors"]["joint"]["stats"]
    for part in ("train", "hold"):
        data = list(rows(part))
        d[part] = {}
        for kind in KINDS:
            group = [r for r in data if r["dtype"] == kind]

            def probs(k, enabled, group=group):
                m = read_net(folder(ARMS[k]))
                if not enabled:
                    with torch.no_grad():
                        m.edges.zero_()
                return replay(m, group, False)[0]

            original = probs("parent", True)
            trained = probs("joint", True)
            if kind == 10:
                bare = probs("parent", False)
                post = probs("joint", False)
            for h in HEROES:
                fixed = []
                shifts = []
                for a, r in enumerate(group):
                    if r["hero"] != h:
                        continue
                    y = value(r["results"])
                    p, q = original[a], trained[a]
                    target = teacher(r["prob"].astype(float), y, tau[str(kind)]["tau"])
                    fixed.append(compare(target, p, q))
                    if kind == 10:
                        shift = conflict(
                            r["cls_kind"] == 17,
                            p,
                            q,
                            bare[a],
                            post[a],
                            per_stream(r["results"]).mean(0),
                        )
                        if shift:
                            shifts.append(shift)
                d[part][f"{h}/{kind}"] = {
                    "fixed": estimates(fixed),
                    "graph": estimates(shifts),
                }
    return d


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.write_text(encode(report()) + "\n")
