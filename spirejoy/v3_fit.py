"""Offline grouped preference and successful-rollout distillation. No live intervention rules."""

import json
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from v2_env import ROOT, load
from v2_routes import OUT
from v2_signal import V, opt, stats
from v2_train import digest
from v3_data import D, labels
from v3_joint import Joint, build, combat, plan


def utility(d):
    s = stats(d)
    return s["win"] * (0.35 + 0.65 * s["proxy"] ** 3)


def fit(credit=False):
    torch.manual_seed(731)
    torch.set_num_threads(1)
    rank = []
    pairs = []
    fight = []
    supported = set()

    def add(d, j, a, b, w, category):
        ctx, x = build(d["role"], d["path"][j])
        rank.append((ctx, x[a], x[b], w, category))

    def compare(a, b):
        j = next(
            i
            for i, (p, q) in enumerate(zip(a["path"], b["path"], strict=False))
            if p["selected"] != q["selected"]
        )
        p, q = a["path"][j], b["path"][j]
        assert p["actions"] == q["actions"] and p["tokens"] == q["tokens"]
        gap = utility(b) - utility(a)
        pairs.append((j, gap))
        if abs(gap) > 1e-5:
            u, v = (b, a) if gap > 0 else (a, b)
            add(
                u,
                j,
                u["path"][j]["selected"],
                v["path"][j]["selected"],
                min(1, abs(gap) * 3),
                "fork",
            )
        return j

    def decisions(d, k, weight):
        # Only use observed, legal proposals. Classify successful actions vs deferral.
        path = d["path"]
        pos = -1
        examples = []
        first = set()
        for i, (r, e) in enumerate(zip(d["trace"], d["evidence"], strict=True)):
            if e["gap"] is None or e["gap"] <= 0:
                continue
            if credit:
                if r[0] in first:
                    continue
                first.add(r[0])
            while pos + 1 < len(path) and path[pos + 1]["seen"] <= i:
                pos += 1
            if pos < 0:
                continue
            p = path[pos]
            x = combat(
                {
                    "turn": r[2],
                    "room": r[1],
                    "energy": e["energy"],
                    "hp": r[7],
                    "hand": r[9],
                },
                k,
                e["gap"],
            )
            examples.append((plan(d["role"], p), x, float(e["changed"])))
        if examples:
            supported.add(k)
            for z in examples:
                fight.append((*z, weight / len(examples)))

    for f in sorted(OUT.glob("*-default.gz")):
        a = load(f)
        b = load(f.with_name(f.name.replace("-default", "-fork")))
        j = compare(a, b)
        k = V[opt(b["path"][j], b["path"][j]["selected"])][1]
        if b["role"] == "Ironclad":
            alt = load(D / f"combat/{b['seed']}-{k}.gz")
            if alt["outcome"] == "won":
                decisions(alt, k, 1)
            elif b["outcome"] == "won":
                # The attempted override failed. Use only the first genuine divergence.
                idx = next(
                    (i for i, t in enumerate(alt["evidence"]) if t["changed"]), None
                )
                if idx is not None:
                    assert b["trace"][:idx] == alt["trace"][:idx]
                    clone = dict(
                        alt,
                        trace=alt["trace"][: idx + 1],
                        evidence=[
                            dict(e, changed=False) for e in alt["evidence"][: idx + 1]
                        ],
                    )
                    decisions(clone, k, 1)
        else:
            for arm in ["original", "play", "build", "both"]:
                r = load(OUT / f"probe-{b['seed']}-{arm}.gz")
                if r["outcome"] == "won":
                    weight = 1.0
                    if credit:
                        from v2_engine_probe import measure

                        weight = 1 + min(4, len(measure(r)["auto"]))
                    decisions(r, k, weight)
    # Positive examples for follow-up construction are drawn from wins on both routes.
    # Include card rewards and upgrade choices, with equal total mass per trajectory.
    for f in sorted(OUT.glob("probe-*.gz")):
        d = load(f)
        if d["outcome"] != "won":
            continue
        rows = [
            j
            for j, p in enumerate(d["path"])
            if p["act"] >= 2 and p["type"] in (10, 16)
        ]
        for j in rows:
            p = d["path"][j]
            a = p["selected"]
            for b in range(len(p["actions"])):
                if b != a:
                    add(d, j, a, b, 1 / len(rows) / (len(p["actions"]) - 1), "follow")
    clicks = list(labels())
    totals = Counter((d["role"], d["seed"]) for d, _, _ in clicks)
    for d, j, a in clicks:
        p = d["path"][j]
        for b in range(len(p["actions"])):
            if b != a:
                add(
                    d,
                    j,
                    a,
                    b,
                    1 / (len(p["actions"]) - 1) / totals[d["role"], d["seed"]],
                    "click",
                )
    assert len(pairs) == 62

    def tensor(x):
        return torch.from_numpy(np.asarray(x, dtype="f"))

    x, a, b, w, g = zip(*rank, strict=True)
    x, a, b, w = map(tensor, (x, a, b, w))
    x2, a2, y, w2 = map(tensor, zip(*fight, strict=True))
    net = Joint()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    categories = {k: tensor(np.array(g) == k) for k in set(g)}
    print(Counter(g), len(fight), supported, flush=True)
    for epoch in range(71):
        pred = net(x, a)[:, 0] - net(x, b)[:, 0]
        loss = F.softplus(-pred)
        terms = {
            k: (loss * mask * w).sum() / (mask * w).sum()
            for k, mask in categories.items()
        }
        logit = net(x2, a2)[:, 1]
        bc = (
            F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w2
        ).sum() / w2.sum()
        total = (
            terms["fork"]
            + 0.45 * terms["click"]
            + 0.4 * terms["follow"]
            + 0.7 * bc
            + 0.008 * (pred.square().mean() + logit.square().mean())
        )
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        if epoch in (20, 70):
            print(
                epoch,
                {k: round(v.item(), 4) for k, v in terms.items()},
                bc.item(),
                flush=True,
            )
            torch.save(
                {
                    "state": net.state_dict(),
                    "support": sorted(supported),
                    "parent": digest(ROOT / "blend.pt"),
                    "epoch": epoch + 1,
                },
                D / f"joint{epoch + 100 * int(credit)}.pt",
            )
    (D / ("fit_credit.json" if credit else "fit.json")).write_text(
        json.dumps(
            {
                "pairs": len(pairs),
                "rank": Counter(g),
                "combat": len(fight),
                "support": sorted(supported),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    fit("--credit" in sys.argv)
