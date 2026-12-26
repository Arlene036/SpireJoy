"""Joint second-stage training. All outcomes come from the learner's own play."""

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from g26_eval import HEROES, identity
from g26_model import Scratch, batch
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g34_rollout import collect
from g35_train import hashes as base_hashes
from g36_design import ARMS, BASE, OUT, PRE, STEPS
from g36_objective import observe, prepare
from v8_collect import digest


def hashes():
    return {
        **base_hashes(),
        **{
            s: digest(Path(s))
            for s in (
                "GRAPH36_PLAN.md",
                "g36_design.py",
                "g36_train.py",
                "g36_objective.py",
                "g28_train.py",
                "g27_train.py",
                "g26_model.py",
                "g35_fresh.py",
                "results/graph35-fresh.json",
            )
        },
    }


def init():
    net = Scratch()
    root = json.loads(Path("results/graph35-fresh.json").read_text())
    if (
        root["training"]["fresh"]["blocks"][0]["phase"] != "pre"
        or identity(PRE) != root["models"]["pretrain"]
    ):
        raise ValueError("unverified joy-only export")
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    return net


def optimize(net, opt, episodes, arm):
    natural, panels, targets, audit = prepare(episodes, arm)
    groups, stats = pack(natural, "win" if arm == "win" else "joint")
    stats.update(
        error=0.0,
        steps=0,
        kl=0.0,
        combat=metrics(panels),
        draft=audit,
        projection=0.0,
        n_targets=len(targets),
        policy=observe(natural),
    )
    if arm in ("battle", "repeat", "list"):
        groups.extend(tactical(panels))
    if arm == "win" and not (stats["informative"] or stats["distinct"]):
        return stats
    if targets:
        rs, prices = zip(*targets, strict=True)
        inp, edges, actual, valid = batch(rs)
        q = torch.full_like(actual, -1e7)
        for i, v in enumerate(prices):
            q[i, : len(v)] = torch.tensor(np.asarray(v), dtype=q.dtype)
        teacher = (q / 0.025).softmax(1)
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, a, coef in groups:
            y = net(b, e).masked_fill(~m, -1e7)
            if epoch == 0:
                stats["error"] = max(
                    stats["error"], float((y.detach() - z).abs().max())
                )
            delta = y.log_softmax(1) - logp
            ratio = delta.exp()
            loss = (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            )
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        if targets:
            y = net(inp, edges).masked_fill(~valid, -1e7)
            if epoch == 0:
                stats["error"] = max(
                    stats["error"], float((y.detach() - actual).abs().max())
                )
            aux = 0.006 * cross_entropy(y, teacher)
            aux.backward()
            stats["projection"] = float(aux.detach())
        stats["kl"] = kl
        if not math.isfinite(kl) or stats["error"] > 5e-4:
            raise ValueError("invalid policy replay")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def train(arm, workers):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / arm
    net = init()
    root.mkdir(parents=True, exist_ok=False)
    current = root / "current"
    origin = net.export(current)
    if origin != identity(PRE):
        raise ValueError("different actor")
    source = hashes()
    (root / "protocol.json").write_text(
        json.dumps({"arm": arm, "start": origin, "source": source, "steps": STEPS})
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    fn = partial(collect, full=True)
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("x") as f:
        for i in range(STEPS):
            t = time.monotonic()
            start = net.export(current)
            jobs = [
                (
                    current,
                    h,
                    BASE + 8 * i + n,
                    s,
                    root / f"{h}-{n}-{s}.bin",
                    s == 1,
                    False,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda job: fn(*job), jobs))
            cells = {
                h: {
                    k: sum(r[k] for r, *_ in episodes if r["hero"] == h)
                    for k in (
                        "floor",
                        "acts",
                        "won",
                        "cleared",
                        "joy",
                        "cap",
                        "elite",
                        "steps",
                    )
                }
                for h in HEROES
            }
            if any(v["cap"] for v in cells.values()):
                raise ValueError("capped game")
            stats = optimize(net, opt, episodes, arm)
            row = dict(
                step=i + 1,
                start=start,
                seconds=time.monotonic() - t,
                cells=cells,
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
            print(
                i + 1,
                [round(v["floor"] / 16, 2) for v in cells.values()],
                sum(v["acts"] for v in cells.values()),
                stats["steps"],
                stats["combat"].get("clear_switch", 0),
                round(row["seconds"], 2),
                flush=True,
            )
    if hashes() != source:
        raise ValueError("changed training source")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{STEPS}")))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
