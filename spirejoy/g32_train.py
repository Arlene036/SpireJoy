"""Matched clipped policy updates on runs, legal menus and replayed fights."""

import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch, batch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import pack
from g28_train import metrics, tactical
from g32_build import BIN
from g32_probe import OUT, PRE
from g32_rollout import ARMS, BASE, STEPS, collect
from v8_collect import digest


def hashes():
    return {
        str(k): digest(Path(k))
        for k in (
            "GRAPH32_PLAN.md",
            "g32_build.py",
            "g32_probe.py",
            "g32_rollout.py",
            "g32_train.py",
            "g26_model.py",
            "g26_train.py",
            "g27_train.py",
            "g28_train.py",
            "g30_rollout.py",
            "joyrm/settled30.py",
            "joyrm/scratch27.py",
            "joyrm/curriculum29.py",
            "joyrm/combat28.py",
            "v9_data.py",
            "v9_score.py",
            BIN,
        )
    }


def init(arm):
    net = Scratch()
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    prior = json.loads(Path("results/graph31.json").read_text())["locks"]["joint"][
        "model"
    ]
    if identity(PRE) != prior or not torch.equal(
        net.edges, torch.tensor(COEFS["strong"])
    ):
        raise ValueError("parent or graph changed")
    if arm == "strong":
        net.edges.mul_(2)
    return net


def boost(x):
    # pack forms (W + joy)/2. Offset its copy only, preserving the scorer's J.
    return dict(x, joy=x["joy"] + 0.3 * x["elite"] + 0.7 * int(x["acts"] > 0))


def bridge(episodes):
    return [
        (
            boost(g),
            [
                dict(r, branches=[boost(y) for y in r["branches"]])
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for g, rows in episodes
    ]


def rehearsal(rows):
    rows = sorted(rows, key=lambda x: x[0]["n_tok"])
    for i in range(0, len(rows), 48):
        sample, weights = zip(*rows[i : i + 48], strict=True)
        b, e, z, m = batch(sample)
        logp = z.log_softmax(1)
        w = torch.nn.functional.one_hot(
            torch.tensor([r["a"] for r in sample]), z.shape[1]
        ).float()
        adv = torch.tensor(weights, dtype=torch.float32)[:, None]
        yield b, e, z, m, logp, logp.exp(), w, adv, 0.12 / len(rows)


def optimize(net, opt, episodes, arm):
    practice = arm != "win"
    natural = [
        (g, [r for r in rows if r["sample"] or "edge" in r])
        for g, rows, _, _ in episodes
    ]
    panels = [r for _, rows, _, _ in episodes for r in rows if "tactics" in r]
    if arm in ("bridge", "strong"):
        natural = bridge(natural)
    groups, stats = pack(natural, "joint" if practice else "win")
    stats.update(
        steps=0,
        maxerr=0.0,
        kl=0.0,
        combat=metrics(panels),
        extra=sum((x[3] for x in episodes), Counter()),
    )
    if not (practice or stats["distinct"] or stats["informative"]):
        return stats
    if practice:
        groups = [
            (*g[:-1], g[-1] * 0.20 / 0.55 if g[0].is_combat.all() else g[-1])
            for g in groups
        ]
        groups.extend(tactical(panels))
        groups.extend(rehearsal([v for x in episodes for v in x[2]]))
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, a, coef in groups:
            pred = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                stats["maxerr"] = max(
                    stats["maxerr"], float((pred.detach() - z).abs().max())
                )
            delta = pred.log_softmax(1) - logp
            rho = delta.exp()
            loss = -coef * (w * torch.minimum(rho * a, rho.clamp(0.8, 1.2) * a)).sum()
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        stats["kl"] = kl
        if stats["maxerr"] > 5e-4 or not math.isfinite(kl):
            raise ValueError("policy replay mismatch")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def train(arm, jobs):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / arm
    net = init(arm)
    root.mkdir(parents=True, exist_ok=False)
    policy = root / "current"
    start = net.export(policy)
    parent = identity(PRE)
    if any(start[k] != parent[k] for k in ("build", "combat")) or (
        arm != "strong" and start != parent
    ):
        raise ValueError("changed tower initialization")
    (root / "protocol.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "steps": STEPS,
                "parent": parent,
                "start": start,
                "source": hashes(),
            }
        )
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    with ThreadPoolExecutor(jobs) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(STEPS):
            t = time.monotonic()
            start = net.export(policy)
            jobspec = [
                (
                    policy,
                    h,
                    BASE + i * 8 + n,
                    s,
                    root / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                    arm in ("replay", "bridge", "strong"),
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda x: collect(*x), jobspec))
            info = optimize(net, opt, episodes, arm)
            cells = {
                h: {
                    k: sum(g[k] for g, _, _, _ in episodes if g["hero"] == h)
                    for k in (
                        "floor",
                        "joy",
                        "cleared",
                        "won",
                        "cap",
                        "acts",
                        "elite",
                        "steps",
                    )
                }
                for h in HEROES
            }
            row = dict(
                step=i + 1,
                start=start,
                cells=cells,
                seconds=time.monotonic() - t,
                **info,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                [round(x["floor"] / 16, 2) for x in cells.values()],
                sum(x["acts"] for x in cells.values()),
                info["extra"]["used"],
                info["steps"],
                round(row["seconds"], 2),
                flush=True,
            )
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
    if hashes() != json.loads((root / "protocol.json").read_text())["source"]:
        raise ValueError("changed trainer")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{STEPS}")))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
