"""Compare terminal objectives with a sparse, verified combat correction."""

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
from g31_build import BIN
from g31_rollout import ARMS, BASE, OUT, PRE, STEPS, collect
from joyrm.curriculum29 import local
from v8_collect import digest


def hashes():
    return {
        str(k): digest(Path(k))
        for k in (
            "GRAPH31_PLAN.md",
            "g31_build.py",
            "g31_rollout.py",
            "g31_train.py",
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
    prior = json.loads(Path("results/graph30.json").read_text())["locks"]["settled"][
        "model"
    ]
    if identity(PRE) != prior or not torch.equal(
        net.edges, torch.tensor(COEFS["strong"])
    ):
        raise ValueError("parent or graph changed")
    if arm == "blind":
        net.edges.zero_()
    return net


def hinge(logits, old, targets):
    if targets.shape != logits.shape or not targets.any(1).all():
        raise ValueError("invalid rescue mask")
    primary = old.argmax(1, keepdim=True)
    if targets.gather(1, primary).any():
        raise ValueError("leader cannot be its own alternative")
    best = logits.masked_fill(~targets, -torch.inf).max(1).values
    return torch.relu(0.5 + logits.gather(1, primary).flatten() - best).sum()


def correction(net, panels):
    selected = [v for v in panels if v.get("rescue")]
    for i in range(0, len(selected), 32):
        part = selected[i : i + 32]
        b, e, z, m = batch(part)
        target = torch.zeros_like(m)
        for j, r in enumerate(part):
            target[j, r["rescue"]] = True
        if (target & ~m).any():
            raise ValueError("illegal alternative")
        yield (0.01 / len(panels)) * hinge(net(b, e), z, target)


def optimize(net, opt, episodes, arm):
    practice = arm != "win"
    phase = arm if arm in ("win", "joint") else "boss"
    natural = [
        (g, [r for r in rows if r["sample"] or "edge" in r]) for g, rows, _ in episodes
    ]
    panels = [r for _, rows, _ in episodes for r in rows if "tactics" in r]
    if practice:
        for r in panels:
            for v in r["tactics"]:
                v["value"] = local(v, "delayed")
    groups, stats = pack(natural, phase)
    stats.update(
        steps=0,
        maxerr=0.0,
        kl=0.0,
        margin=0.0,
        combat=metrics(panels),
        extra=sum((s for _, _, s in episodes), Counter()),
    )
    if not (practice or stats["distinct"] or stats["informative"]):
        return stats
    if practice:
        groups = [
            (*g[:-1], g[-1] * 0.20 / 0.55 if g[0].is_combat.all() else g[-1])
            for g in groups
        ]
        groups.extend(tactical(panels))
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
        if arm in ("repeat", "blind"):
            for term in correction(net, panels):
                if not epoch:
                    stats["margin"] += float(term.detach())
                term.backward()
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
        arm != "blind" and start != parent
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
                    arm in ("repeat", "blind"),
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda x: collect(*x), jobspec))
            info = optimize(net, opt, episodes, arm)
            cells = {
                h: {
                    k: sum(g[k] for g, _, _ in episodes if g["hero"] == h)
                    for k in ("floor", "joy", "cleared", "won", "cap", "acts", "steps")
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
                info["extra"]["retained"],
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
