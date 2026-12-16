"""Fit a context-aware correction to the *served* scores, without a retrieval gate."""

import json
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from v2_env import ROOT, load
from v2_routes import OUT
from v2_signal import V, opt
from v3_data import D, labels
from v3_eval import Player
from v3_fit import utility
from v3_joint import build
from v3_memory import used


def teacher_rows():
    for f in sorted(OUT.glob("*-default.gz")):
        a = load(f)
        b = load(f.with_name(f.name.replace("-default", "-fork")))
        j = next(
            i
            for i, (p, q) in enumerate(zip(a["path"], b["path"], strict=False))
            if p["selected"] != q["selected"]
        )
        p = b["path"][j]
        key = V[opt(p, p["selected"])][1]
        seed = b["seed"]
        files = (
            [D / f"combat/{seed}-{key}.gz"]
            if b["role"] == "Ironclad"
            else [OUT / f"probe-{seed}-{arm}.gz" for arm in ("build", "play", "both")]
        )
        yield a, j, [[a], [b] + [load(g) for g in files]]
    for f in sorted((ROOT / "fork").glob("*.gz")):
        d = load(f)
        if d.get("siblings"):
            j = next(i for i, p in enumerate(d["path"]) if p.get("saved"))
            yield d, j, [[r] for r in [d, *d["siblings"]]]


def target(r, j):
    # The same success criterion on all continuations, skip included.
    p = r["path"][j]
    a = p["selected"]
    if p["kinds"][a] == 17:
        realized = used(r, j, V[opt(p, a)][1])
    else:
        realized = int(r["outcome"] == "won")
    return 0.55 * utility(r) + 0.45 * realized


def head():
    return nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))


def embeddings(net, role, p):
    s, x = build(role, p)
    ctx = net.plan(torch.from_numpy(s)).expand(len(x), -1)
    card = net.card(torch.from_numpy(x))
    return torch.cat((ctx, card, ctx * card), -1)


def adjust(model, x):
    y = model(x).flatten()
    return y - y.mean()


class Distilled(Player):
    def __init__(self, weight=1.0):
        super().__init__(170, 0.14, 0.8)
        self.correction = head().eval()
        self.weight = weight

    @torch.no_grad()
    def draft(self, c, p, h, path):
        a = super().draft(c, p, h, path)
        if p["type"] != 10:
            return a
        x = embeddings(self.model, c, p)
        y = adjust(self.correction, x) * self.weight
        p["correction"] = y.tolist()
        scores = torch.tensor(p["new"]) + self.scale * torch.tensor(p["delta"]) + y
        return int(scores.argmax())


def fit(mode="distill"):
    torch.set_num_threads(1)
    torch.manual_seed(38192)
    agent = Distilled()
    rows = []

    def add(d, j, actions, y, weight, source):
        p = dict(d["path"][j])
        agent.parent(d["role"], p, d["trace"][: p["seen"]], d["path"][:j])
        with torch.no_grad():
            x = embeddings(agent.model, d["role"], p)
            score = torch.tensor(p["new"]) + 0.14 * agent.model.head(x)[:, 0]
        rows.append((x, score, actions, y, weight, source))

    for d, j, branches in teacher_rows():
        actions = []
        values = []
        for trails in branches:
            p = trails[0]["path"][j]
            assert all(
                t["path"][j]["tokens"] == d["path"][j]["tokens"]
                and t["path"][j]["selected"] == p["selected"]
                for t in trails
            )
            actions.append(p["selected"])
            if mode == "upside":
                # Use only terminal and combat outcomes, including for skip.
                values.append(max(utility(r) for r in trails))
            else:
                values.append(sum(target(r, j) for r in trails) / len(trails))
        if max(values) > 0:
            # Soft targets retain several winning continuations. No label for all-loss sets.
            add(d, j, actions, torch.softmax(torch.tensor(values) * 4, 0), 1, "branch")
    clicks = list(labels())
    counts = Counter((d["role"], d["seed"]) for d, _, _ in clicks)
    for d, j, i in clicks:
        n = len(d["path"][j]["actions"])
        add(
            d,
            j,
            list(range(n)),
            F.one_hot(torch.tensor(i), n).float(),
            1 / counts[d["role"], d["seed"]],
            "click",
        )
    # Anchor unrelated screens from the training archive.
    folder = ROOT / "train_warm"
    paths = sorted(folder.glob("*.gz"))[:32]
    if mode == "upside":
        paths = [
            p
            for c in ("Ironclad", "Silent")
            for p in sorted(folder.glob(f"{c}-*.gz"))[:16]
        ]
    for f in paths:
        d = load(f)
        for j, p in enumerate(d["path"]):
            if p["type"] == 10 and j % 3 == 0:
                add(d, j, list(range(len(p["actions"]))), None, 1, "anchor")
    data = Counter(r[-1] for r in rows)
    print(data, flush=True)
    m = agent.correction
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.012)
    weights = {"branch": 1.0, "click": 0.25, "anchor": 1.2}
    # Pack the variable length menus once. Compute loss on tested actions only.
    n = max(len(x) for x, *_ in rows)
    x = torch.stack([F.pad(a, (0, 0, 0, n - len(a))) for a, *_ in rows])
    logits = torch.full((len(rows), n), -1e6)
    y = torch.zeros_like(logits)
    w = torch.zeros(len(rows))
    for i, (_, s, idx, t, weight, kind) in enumerate(rows):
        logits[i, idx] = s[idx]
        y[i, idx] = s.softmax(0) if t is None else t
        w[i] = weights[kind] * weight / (len(counts) if kind == "click" else data[kind])
    for _ in range(110):
        delta = m(x).squeeze(-1)
        loss = (
            -(w[:, None] * y * (logits + delta).log_softmax(-1)).sum()
            + 0.002 * delta.square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save({"weights": m.state_dict(), "parent": agent.stamp}, D / f"{mode}.pt")
    (D / f"{mode}-fit.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    import sys

    fit("upside" if "--upside" in sys.argv else "distill")
