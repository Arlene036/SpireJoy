"""Matched runs with direction-blind and return-ranked pair losses."""

import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import pack
from g28_train import metrics, tactical
from g32_rollout import collect
from g32_train import bridge, rehearsal
from g32_train import hashes as parent_hashes
from g33_design import ARMS, BASE, OUT, PRE, STEPS
from g33_ranking import pair_cost, pairs
from v8_collect import digest


def hashes():
    return {
        **parent_hashes(),
        **{
            s: digest(Path(s))
            for s in (
                "GRAPH33_PLAN.md",
                "g33_design.py",
                "g33_train.py",
                "g33_ranking.py",
            )
        },
    }


def init():
    net = Scratch()
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    prior = json.loads(Path("results/graph32.json").read_text())["locks"]["bridge"][
        "model"
    ]
    if identity(PRE) != prior or not torch.equal(
        net.edges, torch.tensor(COEFS["strong"])
    ):
        raise ValueError("parent or graph changed")
    return net


def optimize(net, opt, episodes, arm):
    practice = arm != "win"
    natural = [
        (g, [r for r in rows if r["sample"] or "edge" in r])
        for g, rows, _, _ in episodes
    ]
    panels = [r for _, rows, _, _ in episodes for r in rows if "tactics" in r]
    if practice:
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
    rank = []
    if arm in ("rank", "smooth", "dual"):
        swept = [r for _, rows in natural for r in rows if "branches" in r]
        rank.extend(pairs(swept, 0.20, smooth=arm == "smooth"))
    if arm == "dual":
        rank.extend(pairs(panels, 0.05, combat=True))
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
        aux = 0.0
        for b, e, z, m, values, scale, smooth in rank:
            pred = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                stats["maxerr"] = max(
                    stats["maxerr"], float((pred.detach() - z).abs().max())
                )
            cost = scale * pair_cost(pred, values, m, smooth).sum()
            aux += float(cost.detach())
            cost.backward()
        stats["aux_cost"] = aux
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
