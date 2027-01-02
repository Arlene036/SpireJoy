"""Evaluate swaps on held-out states, with fixed continuations and equal menu weight."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g131_play as play
import g131_train as fit
from g26_eval import encode
from g76_train import read_net
from g120_fit import conflict, estimates
from g128_train import logits, unpack
from g129_objective import targets
from g130_diagnostics import metrics
from g130_follow import crossover
from v8_collect import digest

ACTORS = ("parent", "dense", *play.NEW)
COMPARE = (
    ("mixed", "parent"),
    ("mixed", "dense"),
    ("mixed", "progress"),
    ("mixed", "solo"),
    ("solo", "early"),
)


def evaluate(r, dist, scale, late):
    combat = r["tag"] == "combat"
    take = r["cls_kind"] == 17
    end = r["cls_kind"] == 3
    n = r["n_classes"]
    p = {k: v[:n] for k, v in dist.items()}
    if not np.allclose(p["parent"], r["prob"], atol=5e-5) or any(
        not np.isclose(v.sum(), 1.0) for v in p.values()
    ):
        raise ValueError("changed distribution")
    if not combat:
        for k in ("mixed0", "mixed4"):
            if not np.allclose(p[k][~take], p["mixed"][~take], atol=3e-6, rtol=0):
                raise ValueError("skip probability changed")
    q = r["q"]
    if late:
        outcome = q.mean((0, 1))
        y = targets(q.mean(0), p["parent"], scale)["joint"]
    else:
        outcome = q.mean(0)
        y = targets(q, p["parent"], scale)["joint"]
    score = {"equal": int(np.ptp(outcome[:, 1]) < 1e-9)}
    for suffix in ("", "0"):
        for k in ACTORS:
            key = k + suffix
            for m, v in metrics(p[key], p["parent" + suffix], y, outcome, end).items():
                score[key + "/" + m] = v
        for a, b in COMPARE:
            for m in ("value", "end", "progress", "kl"):
                score[f"{a}-{b}{suffix}/{m}"] = (
                    score[a + suffix + "/" + m] - score[b + suffix + "/" + m]
                )
    if late:
        for field, i in (("joint", 1), ("progress", 0)):
            for key, v in crossover(q[..., i]).items():
                score[field + "/" + key] = v
        for i, actor in enumerate(fit.bank.POLICIES):
            score["mixed_vs_parent_" + actor] = float(
                (p["mixed"] - p["parent"]) @ q[i, :, :, 1].mean(0)
            )
    if combat:
        return score, None
    for name, a, b in (("graph", "mixed", "mixed0"), ("boost", "mixed4", "mixed")):
        score[name + "/value"] = float((p[a] - p[b]) @ outcome[:, 1])
        score[name + "/switch"] = int(p[a].argmax() != p[b].argmax())
    return score, conflict(
        take, p["parent"], p["mixed"], p["parent0"], p["mixed0"], outcome[:, 1]
    )


def analyze(items, nets, scale, late):
    combat = items[0]["tag"] == "combat"
    seen = []
    active = []
    for pos in range(0, len(items), 32):
        block = items[pos : pos + 32]
        args, _, pad = unpack([r["case"] for r in block])

        def predict(z, mask=pad):
            return z.masked_fill(mask, -1e7).double().softmax(1).numpy()

        dist = {}
        for k, net in nets.items():
            for suffix, gain in (("", 1), ("0", 0), ("4", 4)):
                if gain == 4 and (combat or k != "mixed"):
                    continue
                dist[k + suffix] = predict(
                    logits(net, *args[:-1], args[-1] * gain, combat)
                )
        for j, r in enumerate(block):
            result, edges = evaluate(r, {k: v[j] for k, v in dist.items()}, scale, late)
            seen.append(result)
            if edges:
                active.append(edges)
    return {"full": estimates(seen), "active": estimates(active)}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    trained = json.loads(fit.OUT.read_text())
    nets = {k: read_net(play.folder(play.ARMS[k])) for k in ACTORS}
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                fit.OUT,
                "g131_diagnostics.py",
                "g130_follow.py",
                "g130_diagnostics.py",
                "g120_fit.py",
                "g65_panel.py",
                fit.bank.mark("hold"),
                fit.first.data.mark("hold"),
                *(play.folder(play.ARMS[k]) / "scratch.pt" for k in ACTORS),
            )
        }
    }
    for split, load, rows in (
        ("early", fit.first.cache, fit.first.data.records("hold")),
        ("late", fit.cache, fit.bank.records("hold")),
    ):
        errors = Counter()
        data = load(rows, nets["parent"], errors)
        doc[split] = {}
        for key, v in data.items():
            scales = trained["groups"][key]["late" if split == "late" else "six"]
            stat = analyze(v, nets, scales, split == "late")
            doc[split][key] = stat
            x = stat["full"]["metrics"]
            print(
                split,
                key,
                len(v),
                {
                    k: round(x[k][0], 5)
                    for k in (
                        "mixed0/end",
                        "mixed-parent0/value",
                        "mixed-parent/value",
                        "mixed-parent/kl",
                    )
                },
                flush=True,
            )
        doc[split + "_errors"] = errors
    doc["opportunities"] = json.loads(fit.bank.src.mark("hold").read_text())["counts"]
    doc["trials"] = json.loads(fit.bank.mark("hold").read_text())["groups"]
    Path("results/graph131-diagnostics.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
