"""Estimate the change in relative scores caused by changing the deck under a fixed offer."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g4_fit import safe
from kg_fit import actor_files, batches, parent, step
from kg_run import ROLES, ROOT, TRAIN, check, digest, inputs, prior, read, write
from relay_context import transplant
from v9_data import decode

STEPS = 12
LAMBDA = 6


def data():
    src = check("parent", 0, True)
    groups = defaultdict(list)
    for h in ROLES:
        for s in TRAIN:
            f = src / f"{h}-{s}.gz"
            (g,) = read(f)
            menus = {p[-1]: (p, q) for p, q in zip(g["picks"], g["kg"], strict=True)}
            for x in decode(f.with_suffix(".bin")):
                if x["dtype"] != 10 or list(x["cls_kind"]) != [17, 17, 17, 18]:
                    continue
                p, (_, deck, k, _) = menus[x["index"]]
                groups[h, p[0]].append(
                    (s, dict(x, act=p[0], opts=p[2]), deck, np.asarray(k[:3]))
                )
    pairs = []
    rng = np.random.default_rng(983284)
    for rows in groups.values():
        for s, x, deck, k in rows:
            others = [
                (y, d) for v, y, d, _ in rows if v != s and abs(len(deck) - len(d)) <= 3
            ]
            if not others:
                continue
            best = None
            for a in rng.choice(len(others), min(8, len(others)), replace=False):
                y, d = others[a]
                change = k - prior(d, x["opts"], inputs())[:3]
                if best is None or np.ptp(change) > np.ptp(best[1]):
                    best = y, change
            if np.ptp(best[1]) >= 0.2:
                pairs.append((x, transplant(best[0], x), best[1]))
    return pairs


def centered(x):
    return x - x.mean(-1, keepdims=True)


def prepare(net):
    import torch

    from loom_net import forward

    items = []
    pairs = data()
    for left, right, change in pairs:
        for raw in (left, right):
            items.append(
                {
                    "raw": raw,
                    "route": 0,
                    "weight": 0.0,
                    "adv": 0.0,
                    "bias": np.zeros(4, dtype="f"),
                }
            )
    parts = batches(net, items)
    order = np.argsort(np.argsort([u["raw"]["n_tok"] for u in items], kind="stable"))
    with torch.no_grad():
        for b in parts:
            b["ref"] = forward(net, b)[0].clone()
    expected = torch.as_tensor(np.stack([d for _, _, d in pairs]), dtype=torch.float)
    return parts, order, centered(expected)


def objective(net, prep, reverse, train):
    import torch

    from loom_net import forward

    parts, order, target = prep
    with torch.set_grad_enabled(train):
        y = torch.cat([(forward(net, b)[0] - b["ref"]) * 1.5 for b in parts])[
            order
        ].view(-1, 2, 4)
        u = centered(y[:, :, :3])
        diff = u[:, 0] - u[:, 1]
        loss = ((diff - (-1 if reverse else 1) * LAMBDA * target) ** 2).mean()
        # Penalize menu-wide drift and changes in the skip margin.
        drift = (u.mean(1) ** 2).mean() + (
            y[:, :, :3].mean(2) - y[:, :, 3]
        ).square().mean()
        if train:
            (loss + 0.35 * drift).backward()
        return [loss.item(), drift.item(), (diff * target).mean().item()]


def fit(label, reverse, prep, valid, initial):
    import torch

    from loom_net import groups

    net = parent()
    net.load_state_dict(initial)
    g = groups(net)
    # Only train the last build block. Keep both scalar readouts unchanged.
    for p in g["build"]:
        p.requires_grad_(False)
    net.build_last.requires_grad_(True)
    opt = torch.optim.Adam(net.build_last.parameters(), lr=0.00015)
    hist = []
    best_i = 0
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        d = step(net, valid, False)
        d["pair"] = objective(net, prep, reverse, j < STEPS)
        d["pass"] = safe(d)
        print(label, j, d["pair"], [x[1] for x in d["values"]], d["pass"], flush=True)
        hist.append(d)
        if d["pass"] and d["pair"][0] < hist[best_i]["pair"][0]:
            best_i = j
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if j < STEPS:
            opt.step()
    if not best_i:
        raise ValueError("no improvement under KL cap")
    net.load_state_dict(best)
    out = ROOT / label
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": best}, out / "joint.pt")
    report = json.loads((ROOT / "edgelink/summary.json").read_text())
    report.update(
        parent=report["actors"],
        actors=list(map(digest, files)),
        contrast={
            "scale": LAMBDA,
            "reverse": reverse,
            "pairs": len(prep[2]),
            "source": digest(Path(__file__)),
            "history": hist,
            "selected": best_i,
        },
    )
    write(out / "summary.json", report)


if __name__ == "__main__":
    import torch

    from g4_data import load

    torch.set_num_threads(4)
    net = parent()
    net.load_state_dict(
        torch.load(ROOT / "edgelink/joint.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    valid = [b for b in load(net)[0] if b["route"] != 2]
    prep = prepare(net)
    print(len(prep[2]), flush=True)
    for arm in ("edgecontext", "edgereverse"):
        fit(arm, arm == "edgereverse", prep, valid, net.state_dict())
