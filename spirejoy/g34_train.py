"""Outcome PPO with a small draft comparison on independently repeated branches."""

import json
import math
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from g26_eval import HEROES, identity
from g26_model import batch
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g32_train import rehearsal
from g33_train import hashes as parent_hashes
from g33_train import init
from g34_build import BIN
from g34_credit import bonus, choose, identify, total
from g34_design import ARMS, BASE, OUT, PRE, STEPS
from g34_rollout import collect
from v8_collect import digest


def hashes():
    return {
        **parent_hashes(),
        **{
            str(s): digest(Path(s))
            for s in (
                BIN,
                "GRAPH34_PLAN.md",
                "g34_design.py",
                "g34_credit.py",
                "g34_build.py",
                "g34_train.py",
                "g34_rollout.py",
                "g33_train.py",
            )
        },
    }


def prepare(episodes, arm, rng):
    natural = []
    pool = []
    audit = Counter()
    for g, rows, _, _ in episodes:
        data = []
        for r in rows:
            if not (r["sample"] or "edge" in r):
                continue
            if "trials" in r:
                trials = r["trials"]
                scores = np.array([[total(v, arm) for v in row] for row in trials])
                eligible = identify(r["logits"], scores)
                repeats, options = scores.shape
                audit.update(menus=1, continuations=repeats * options)
                for row in trials:
                    for v in row:
                        audit.update(
                            first=int(v["acts"] > 0),
                            second=int(v["acts"] > 1),
                            won=v["won"],
                        )
                if eligible is not None:
                    pool.append((r, *eligible))
                # pack uses 0.5*(won + joy) for joint. Invert that linear
                # transform in a temporary copy, leaving observed J untouched.
                q = scores.mean(0)
                w = np.array([[v["won"] for v in row] for row in trials]).mean(0)
                r = dict(
                    r,
                    branches=[
                        {
                            "won": float(v),
                            "joy": float(2 * u - v),
                            "cleared": sum(t[j]["cleared"] for t in trials) / repeats,
                            "acts": sum(t[j]["acts"] for t in trials) / repeats,
                        }
                        for j, (u, v) in enumerate(zip(q, w, strict=True))
                    ],
                )
            data.append(r)
        natural.append((dict(g, joy=g["joy"] + 2 * bonus(g, arm)), data))
    selected = choose(pool, arm, rng)
    audit.update(
        single=len(pool),
        confirmed=sum(int(x[-1]) for x in pool),
        used=len(selected),
        matched=sum(int(x[-1]) for x in selected),
    )
    return natural, selected, audit


def optimize(net, opt, episodes, arm, rng, *, replay_scale=1.0):
    practice = arm != "win"
    natural, selected, audit = prepare(episodes, arm, rng)
    panels = [r for _, rows, _, _ in episodes for r in rows if "tactics" in r]
    groups, stats = pack(natural, "joint" if practice else "win")
    stats.update(
        steps=0,
        maxerr=0.0,
        kl=0.0,
        combat=metrics(panels),
        extra=sum((x[3] for x in episodes), Counter()),
        draft=dict(audit),
    )
    if not (practice or stats["distinct"] or stats["informative"]):
        return stats
    if practice:
        groups = [
            (*g[:-1], g[-1] * 0.2 / 0.55 if g[0].is_combat.all() else g[-1])
            for g in groups
        ]
        groups.extend(tactical(panels))
        for group in rehearsal([v for x in episodes for v in x[2]]):
            groups.append((*group[:-1], group[-1] * replay_scale))
    if selected:
        sample, better, top, _ = zip(*selected, strict=True)
        inputs, edge, old_z, mask = batch(sample)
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
        if selected:
            y = net(inputs, edge).masked_fill(~mask, -1e7)
            if not epoch:
                stats["maxerr"] = max(
                    stats["maxerr"], float((y.detach() - old_z).abs().max())
                )
            idx = torch.arange(len(sample))
            aux = 0.01 * softplus(y[idx, top] - y[idx, better]).sum() / audit["menus"]
            aux.backward()
            stats["aux_cost"] = float(aux.detach())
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
    net = init()
    if (
        identity(PRE)
        != json.loads(Path("results/graph33.json").read_text())["locks"]["win"]["model"]
    ):
        raise ValueError("different starting point")
    root.mkdir(parents=True, exist_ok=False)
    policy = root / "current"
    start = net.export(policy)
    parent = identity(PRE)
    if start != parent:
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
                    s == 1,
                    arm != "win",
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda x: collect(*x), jobspec))
            info = optimize(net, opt, episodes, arm, random.Random(BASE + i))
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
