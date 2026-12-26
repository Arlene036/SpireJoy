"""Estimate one-decision transfer against a common continuation policy."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import Scratch, batch
from g27_graph import COEFS
from g33_design import ARMS, OUT, PRE, STEPS
from g33_probe import lock, read_row


def interval(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return None
    rng = np.random.default_rng(3319)
    m = x[rng.integers(0, len(x), size=(5000, len(x)))].mean(axis=1)
    return [float(x.mean()), *np.quantile(m, [0.025, 0.975]).tolist()]


def prob(z):
    q = np.exp(z - z.max())
    return q / q.sum()


def best(x):
    i = int(x.argmax())
    return i if x[i] - np.delete(x, i).max() > 1e-8 else None


def labels(menu):
    v = np.array(menu["values"], dtype=float)
    if v.shape != (5, menu["n"], 4) or not np.isfinite(v).all():
        raise ValueError("wrong panel")
    old = np.asarray(menu["logits"])
    chosen = best(v[0, :, 0])
    top = int(old.argmax())
    # Select a rare winner only using stream 0. Never re-select on confirmation data.
    rare = chosen is not None and prob(old)[chosen] < 0.01
    return chosen, top, rare, v[1:].mean(0)


def discovery(entries):
    gap = []
    skip = []
    count = 0
    survives = 0
    positive = 0
    best_any = 0
    wins = 0
    for m in entries:
        i, top, rare, q = labels(m)
        best_any += int(i is not None)
        wins += np.array(m["values"])[:, :, 3].sum()
        if rare:
            count += 1
            gap.append(q[i, 0] - q[top, 0])
            survives += int(best(q[:, 0]) == i)
            positive += int(gap[-1] > 1e-8)
            skip.append(m["opts"][i][0] == 18)
    return {
        "menus": len(entries),
        "unique": best_any,
        "rare": count,
        "skip": sum(skip),
        "mean_advantage": interval(gap),
        "still_best": survives,
        "positive": positive,
        "wins": int(wins),
        "actions": sum(m["n"] for m in entries) * 5,
    }


def metrics(menu, z, bare):
    i, before, rare, q = labels(menu)
    a = int(z.argmax())
    b = int(bare.argmax())
    p, r = prob(z), prob(bare)
    mask = np.array([k == 18 for k, _ in menu["opts"]])
    result = {
        "expected": p @ q[:, 0],
        "joy": p @ q[:, 1],
        "act1": p @ q[:, 2],
        "top_score": q[a, 0],
        "p_skip": p[mask].sum(),
        "entropy": float(-(p * np.log(np.maximum(p, 1e-300))).sum()),
        "extreme": int(p.max() >= 0.995),
        "changed": int(before != a),
        "swap": int(a != b),
        "graph_tv": abs(p - r).sum() / 2,
        "graph_gain": (p - r) @ q[:, 0],
        "top_graph_gain": q[a, 0] - q[b, 0],
        "max_transfer": q[:, 0].max() - q[before, 0],
    }
    if rare:
        result.update(rare_mass=p[i], rare_top=int(a == i))
        if q[i, 0] > q[before, 0] + 1e-8:
            result.update(confirmed_mass=p[i], confirmed_top=int(a == i))
    return result


def align(entries, scores):
    rows = {
        k: [metrics(m, z, bare) for m, (z, bare) in zip(entries, vec, strict=True)]
        for k, vec in scores.items()
    }
    info = {"panels": discovery(entries), "actors": {}, "pairs": {}}
    for k, records in rows.items():
        info["actors"][k] = {
            label: float(np.mean([r[label] for r in records if label in r]))
            for label in sorted(set().union(*records))
        }
    comparisons = [
        ("ppo", "win"),
        ("rank", "ppo"),
        ("rank", "smooth"),
        ("smooth", "ppo"),
        ("dual", "rank"),
        ("dual", "ppo"),
    ]
    for a, b in comparisons:
        if a not in rows or b not in rows:
            continue
        pair = {
            label: interval(
                [
                    x[label] - y[label]
                    for x, y in zip(rows[a], rows[b], strict=True)
                    if label in x and label in y
                ]
            )
            for label in (
                "expected",
                "top_score",
                "joy",
                "act1",
                "rare_mass",
                "confirmed_mass",
                "graph_gain",
                "entropy",
            )
        }
        pair["changes"] = sum(
            int(np.argmax(x[0]) != np.argmax(y[0]))
            for x, y in zip(scores[a], scores[b], strict=True)
        )
        info["pairs"][a + "-" + b] = pair
    return info


@torch.no_grad()
def infer(entries, actors):
    results = {k: [] for k in actors}
    rows = [read_row(m) for m in entries]
    for i in range(0, len(rows), 32):
        chunk = rows[i : i + 32]
        b, e, z, m = batch(chunk)
        for k, net in actors.items():
            bare = net(b, torch.zeros_like(e)).masked_fill(~m, -1e7)
            full = bare + e @ net.edges
            if k == "pre" and (z - full).abs().max() > 5e-4:
                raise ValueError("incorrect graph/policy reconstruction")
            for j, r in enumerate(chunk):
                n = r["n_classes"]
                results[k].append(
                    (full[j, :n].double().numpy(), bare[j, :n].double().numpy())
                )
    return results


def check(step):
    torch.set_num_threads(1)
    data = json.loads((OUT / "panel.json").read_text())
    if any(data.get(k) != v for k, v in lock().items()):
        raise ValueError("panel provenance")
    actors = {}
    out = {"models": {}, "evidence": lock(), "step": step}
    for k in ["pre", *ARMS]:
        path = PRE if k == "pre" else OUT / k / f"step{step}"
        if not path.is_dir() and step != STEPS:
            continue
        actor = Scratch()
        actor.load_state_dict(
            torch.load(path / "scratch.pt", weights_only=True, map_location="cpu")
        )
        if not torch.equal(actor.edges, torch.tensor(COEFS["strong"])):
            raise ValueError("different graph settings")
        out["models"][k] = identity(path)
        actors[k] = actor.eval()
    for h in HEROES:
        entries = data[h]
        out[h] = align(entries, infer(entries, actors))
        print(h, out[h]["panels"], flush=True)
        for k, t in out[h]["actors"].items():
            print(
                k,
                *[
                    round(t.get(label, 0), 5)
                    for label in (
                        "expected",
                        "entropy",
                        "extreme",
                        "rare_mass",
                        "p_skip",
                    )
                ],
                flush=True,
            )
    path = (
        Path("results/graph33-fixed.json")
        if step == STEPS
        else OUT / f"panel-{step}.json"
    )
    path.write_text(encode(out) + "\n")


if __name__ == "__main__":
    check(int(sys.argv[1]) if len(sys.argv) > 1 else STEPS)
