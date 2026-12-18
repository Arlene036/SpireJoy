"""Joint PPO through both towers and 16 shared graph parameters. No human inputs."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from g4_data import load, suffixes, targets
from g4_fit import RANK, safe, signature
from g6_run import ARMS, OUT, audit, manifest, spec, tokens
from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel
from kg_fit import RATES, ROUTES, START, STEPS, actor_files, batches, parent, step
from kg_rank import ranked_logits
from kg_run import ROLES, ROOT, TRAIN, check, digest, read, write
from prism_cache import draw, stream
from v9_data import decode

RATE = 0.006


def pack(rels, m):
    import torch

    size = max([1] + [len(f) + 1 for rows, _ in rels for pair in rows for f in pair])
    a = np.zeros((len(rels), m, 2, size, 4), dtype=np.float32)
    for i, (rows, _) in enumerate(rels):
        for j, pair in enumerate(rows):
            for d, f in enumerate(pair):
                if f:
                    a[i, j, d, 1 : 1 + len(f)] = f
    return torch.from_numpy(a), torch.tensor([float(s) for _, s in rels])[:, None]


def head(w, rel):
    # Slot zero always has value and logit zero. Padding does not enter softmax.
    x, scale = rel
    mask = x[..., 0] == 0
    mask[..., 0] = False
    score, value = (x[..., None, :] * w[:, None, :, :]).sum(-1).unbind(-1)
    return scale * (score.masked_fill(mask, -1e7).softmax(-1) * value).sum((-1, -2))


def project(w, z, b):
    if b["route"]:
        return z
    return ranked_logits(z, {**b, "offset": head(w, b["relation"])})


def episode(src, key, h, s, judge, counter):
    path = src / f"{h}-{s}.gz"
    (g,) = read(path)
    menus = audit(g, spec(key), True)
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344))
    ticks = [next(rng) for _ in range(g["end"])]
    for (_, _, offers, c, idx), (_, _, d, raw) in zip(
        g["picks"], g.pop("kg"), strict=True
    ):
        if len(offers) < 2:
            continue
        z = menus[idx][1]
        srcz = np.array(raw, np.float32) / 1.5
        before = draw(srcz, ticks[idx])
        if draw(z, ticks[idx]) != c or offers[before][0] != offers[c][0]:
            raise ValueError("sampling mismatch")
        counter.update(
            menus=1,
            exposed=int(
                np.ptp([x for x, o in zip(d, offers, strict=True) if o[0] == 17] or [0])
                > 1e-6
            ),
            changed=int(before != c),
        )
    reward = judge.evaluate(g)["reward"]
    if (reward > 0) != g["won"]:
        raise ValueError("terminal outcome")
    views = [[], [], []]
    for x in decode(path.with_suffix(".bin")):
        i = x["index"]
        if x["a"] != draw(x["logits"], ticks[i]):
            raise ValueError("sampling RNG drift")
        counter.update(verified=1)
        k = 2 if x["is_combat"] else int(x["dtype"] != 10)
        feat = None
        if not k:
            feat, z, a = menus.pop(i)
            if x["a"] != a or not np.allclose(z, x["logits"], atol=1e-5, rtol=0):
                raise ValueError("stored policy mismatch")
        if x["n_classes"] > 1:
            views[k].append((x, feat))
    if menus:
        raise ValueError("unmatched offers")
    counter.update(episodes=1, paid=reward, wins=g["won"])
    return views, reward


def data(net, key):
    src = OUT / ("train-" + key)
    if json.loads((src / "config.json").read_text()) != manifest(
        "parent", spec(key), TRAIN, True
    ):
        raise ValueError("rollout manifest")
    judge = Joy16RewardModel()
    logs = {h: Counter() for h in ROLES}
    items = []
    for h, role in enumerate(ROLES):
        pay = []
        for s in TRAIN:
            views, r = episode(src, key, role, s, judge, logs[role])
            pay.append(r)
            for k, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, k, 103])
                n = len(views[k])
                for j in rng.choice(n, min(n, cap or n), replace=False):
                    x, f = views[k][j]
                    items.append(
                        {
                            "raw": x,
                            "relation": f,
                            "route": k,
                            "role": h,
                            "pay": r,
                            "bias": np.zeros_like(x["logits"]),
                        }
                    )
        for k in range(3):
            group = [u for u in items if (u["role"], u["route"]) == (h, k)]
            adv = np.array(
                [r["pay"] - (sum(pay) - r["pay"]) / (len(pay) - 1) for r in group]
            )
            adv /= max(1e-6, np.mean(adv**2) ** 0.5)
            for a, r in zip(adv, group, strict=True):
                r.update(adv=float(a), weight=0.5 / len(group))
            logs[role][ROUTES[k]] = len(group)
    parts = batches(net, items)
    it = iter(sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"])))
    for b in parts:
        rows = [next(it) for _ in b["action"]]
        if b["action"].tolist() != [u["raw"]["a"] for u in rows]:
            raise ValueError("row misalignment")
        if not b["route"]:
            b["relation"] = pack([r["relation"] for r in rows], b["legal"].shape[1])
    return parts, logs


def common_forks():
    parts, _, pay, logs = load(parent())
    targets(parts, pay, suffixes(logs), 1)
    menus = {}
    src = check("parent", 0, True)
    for h, role in enumerate(ROLES):
        for s in TRAIN:
            (g,) = read(src / f"{role}-{s}.gz")
            for (act, _, offers, _, i), (j, deck, _, _) in zip(
                g["picks"], g["kg"], strict=True
            ):
                if i != j:
                    raise ValueError("order")
                menus[(h, s), i] = (deck, offers, act)
    return [b for b in parts if b["pref"] is not None], menus


def order(net, w, parts, train):
    import torch
    from torch.nn.functional import softplus

    from loom_net import forward

    total = 0.0
    with torch.set_grad_enabled(train):
        for b in parts:
            z = project(w, forward(net, b)[0], b)
            loss = (b["pref"] * softplus(z[:, None, :] - z[:, :, None])).sum()
            if train:
                (RANK * loss).backward()
            total += float(loss.detach())
    return total


def fit(key, fork, menus):
    import torch

    from loom_net import groups

    label = "rel6" + key
    net = parent()
    model = spec(key)
    for b in fork:
        b["relation"] = pack(
            [tokens(*menus[j], model) for j in b["ids"]], b["legal"].shape[1]
        )
    parts, logs = data(net, key)
    w = torch.nn.Parameter(torch.tensor(model["weights"]))
    opt = torch.optim.Adam(
        [{"params": p, "lr": RATES[k]} for k, p in groups(net).items()]
        + [{"params": [w], "lr": RATE}]
    )
    history = []
    for j in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        seen = Counter()

        def scoring(z, b, seen=seen):
            y = project(w, z, b)
            if not b["route"]:
                with torch.no_grad():
                    p, q = z.softmax(1), y.softmax(1)
                    skip = (b["kind"] == 18) & b["legal"]
                    if ((p - q) * skip).abs().max() > 2e-6:
                        raise ValueError("skip drift")
                    seen.update(
                        n=len(z),
                        changed=int((y.argmax(1) != z.argmax(1)).sum()),
                        tv=float((p - q).abs().sum() / 2),
                    )
            return y

        row = step(net, parts, j < STEPS, scoring)
        if (not j and row["max_log_error"] > 0.003) or not safe(row):
            raise ValueError(("KL or replay", row))
        row["ppo_grad"] = w.grad.norm(dim=(1, 2)).tolist() if j < STEPS else []
        row.update(
            order=order(net, w, fork, j < STEPS),
            monitor=seen,
            weights=w.detach().tolist(),
        )
        history.append(row)
        print(key, j, seen, row["values"], row["ppo_grad"], flush=True)
        if j < STEPS:
            opt.step()
    out = ROOT / label
    out.mkdir(exist_ok=True)
    files = actor_files(out)
    for i, path in enumerate(files):
        net.export(path, i == 1, label, draft=i == 2)
    torch.save({"model": net.state_dict(), "relation": w.detach()}, out / "joint.pt")
    write(out / "relation.json", {**model, "weights": w.detach().tolist()})
    write(
        out / "summary.json",
        {
            "actors": list(map(digest, files)),
            "start": digest(START),
            "model": digest(PACKAGE),
            "source": {
                f: digest(Path(f))
                for f in (
                    "g6_fit.py",
                    "g6_run.py",
                    "g6_build.py",
                    "knowledge/relation.rs",
                    "kg_fit.py",
                    "loom_net.py",
                    "kg_rank.py",
                    "g4_data.py",
                )
            },
            "inputs": manifest("parent", model, TRAIN, True),
            "collection": signature(),
            "data": logs,
            "history": history,
            "relation": digest(out / "relation.json"),
        },
    )


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser()
    cli.add_argument("arms", nargs="*")
    cli.add_argument("--wait", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    shared = common_forks()
    for key in args.arms or ARMS:
        while (
            args.wait
            and len(list((OUT / ("train-" + key)).glob("*.gz"))) < len(TRAIN) * 2
        ):
            time.sleep(3)
        fit(key, *shared)
