"""Separate graph reranking from parameter changes, using only fixed menu states."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import g128_data as data
import g128_play as play
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g76_train import read_net
from g120_fit import conflict, estimates
from g120_train import replay
from g127_return import per_stream
from g128_objective import draft_target
from v8_collect import digest


def example(r, probs, case):
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    with TemporaryDirectory() as tmp:
        g = data.trace(r["hero"], r["opening"], Path(tmp) / "check")
    j = r["index"]
    _, floor, actions, _, _ = next(z for z in g["picks"] if z[4] == j)
    cards = next(z[1] for z in g["kg"] if z[0] == j)
    if [a[0] for a in actions] != list(r["cls_kind"]):
        raise ValueError("menu order")
    q = per_stream(r["ys"]).mean(0)
    return {
        "hero": r["hero"],
        "case": case,
        "floor": floor,
        "cards": Counter(cards),
        "options": [
            {
                "name": words[x] if t == 17 else "SKIP" if t == 18 else str(t),
                "probabilities": [
                    float(probs[a][i]) for a in ("parent", "joint0", "joint", "joint4")
                ],
                "progress": float(q[i, 0]),
                "joint": float(q[i, 1]),
            }
            for i, (t, x) in enumerate(actions)
        ],
    }


def diagnostics(r, p, scale):
    mask = r["cls_kind"] == 17
    q = per_stream(r["ys"])[:, :, 1]
    for a in ("parent", "joint"):
        if not np.allclose(p[a][~mask], p[a + "0"][~mask], atol=1e-6):
            raise ValueError("shifted skip")
    old, new = p["parent"], p["joint"]
    target = draft_target(q, old, scale)
    cells = {
        "target_tv": float(abs(target - old).sum() / 2),
        "learned_tv": float(abs(new - old).sum() / 2),
        "kl_gain": float(target @ (np.log(new.clip(1e-35)) - np.log(old.clip(1e-35)))),
        "combined_gain": float((new - old) @ q.mean(0)),
        "changed": int(new.argmax() != old.argmax()),
        "graph_changed": int(new.argmax() != p["joint0"].argmax()),
    }
    return cells, conflict(mask, old, new, p["parent0"], p["joint0"], q.mean(0))


@torch.no_grad()
def study():
    torch.set_num_threads(1)
    fit = Path("results/graph128-training.json")
    tau = json.loads(fit.read_text())["data"]["scales"]
    files = [
        fit,
        "g128_alignment.py",
        "g120_fit.py",
        "g120_train.py",
        "g128_objective.py",
        data.mark("train"),
        data.mark("hold"),
        *[play.folder(play.ARMS[k]) / "scratch.pt" for k in ("joint", "parent")],
    ]
    out = {"source": {str(p): digest(Path(p)) for p in files}, "examples": []}
    for part in ("train", "hold"):
        items = []
        for r in data.records(part):
            if r["status"] == "complete":
                items.append(
                    data.thaw(r["row"])
                    | {key: r[key] for key in ("hero", "opening", "ys", "prob")}
                )
        probs = {}
        for key, scale in (
            ("joint", 0),
            ("joint", 1),
            ("joint", 4),
            ("parent", 0),
            ("parent", 1),
        ):
            net = read_net(play.folder(play.ARMS[key]))
            net.edges.mul_(scale)
            k = key if scale == 1 else key + str(scale)
            probs[k] = replay(net, items, k == "parent")[0]
        out[part] = {}
        for h in HEROES:
            all_rows = []
            active = []
            samples = {"graph_changed": [], "changed": []}
            for i, r in enumerate(items):
                if r["hero"] != h:
                    continue
                p = {k: v[i] for k, v in probs.items()}
                cells, m = diagnostics(r, p, tau[h][0][1])
                all_rows.append(cells)
                if m is not None:
                    active.append(m)
                if part == "hold":
                    for key, candidates in samples.items():
                        if cells[key]:
                            ref = "joint0" if key == "graph_changed" else "parent"
                            candidates.append(
                                (float(abs(p["joint"] - p[ref]).sum()), i, p)
                            )
            out[part][h] = {"all": estimates(all_rows), "active": estimates(active)}
            for key, candidates in samples.items():
                if candidates:
                    _, idx, p = sorted(candidates, key=lambda t: t[0])[
                        len(candidates) // 2
                    ]
                    out["examples"].append(example(items[idx], p, key))
    return out


if __name__ == "__main__":
    Path("results/graph128-alignment.json").write_text(encode(study()) + "\n")
