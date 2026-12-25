"""Matched on-policy PPO with same-state combat interventions, sampled only in training."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import HEROES, identity
from g26_model import Scratch, batch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import center, pack
from g28_build import BIN
from g28_rollout import OUT, PRE, collect
from v8_collect import digest

STEPS = 64
BASE = 118100000
ARMS = ("win", "strict", "practice")


def hashes():
    src = (
        "g28_build.py",
        "knowledge/combat28.rs",
        "g28_train.py",
        "g28_rollout.py",
        "joyrm/combat28.py",
        "g27_train.py",
        "g26_model.py",
        "joyrm/scratch27.py",
        "v9_score.py",
        "GRAPH28_PLAN.md",
        BIN,
    )
    return {str(x): digest(Path(x)) for x in src}


def init():
    net = Scratch()
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    locks = json.loads(Path("results/graph27-cross.json").read_text())["locks"][
        "strong-on"
    ]["model"]
    original = identity(PRE)
    if not torch.equal(net.edges, torch.tensor(COEFS["strong"])) or any(
        original[k] != locks[k] for k in ("build", "combat")
    ):
        raise ValueError("unexpected parent")
    return net


def tactical(rows):
    batches = []
    rows = sorted(rows, key=lambda r: r["n_tok"])
    for i in range(0, len(rows), 48):
        part = rows[i : i + 48]
        b, e, z, m = batch(part)
        logp = z.log_softmax(1)
        old = logp.exp()
        q = torch.zeros_like(old)
        for j, r in enumerate(part):
            scores = [v["value"] for v in r["tactics"]]
            if len(scores) != r["n_classes"] or not r["is_combat"]:
                raise ValueError("missing branch")
            q[j, : len(scores)] = torch.tensor(scores)
        batches.append((b, e, z, m, logp, old, old, center(q, old), 0.35 / len(rows)))
    return batches


def metrics(rows):
    stat = Counter(states=len(rows))
    for r in rows:
        options = r["tactics"]
        stat["actions"] += len(options)
        stat["clear_switch"] += int(len({v["clear"] for v in options}) > 1)
        q = [v["value"] for v in options]
        stat["signal"] += int(max(q) - min(q) > 1e-8)
        stat["gap"] += max(q) - q[r["a"]]
        stat["lost_winnable"] += int(
            not options[r["a"]]["clear"] and any(v["clear"] for v in options)
        )
    return dict(stat)


def update(net, opt, episodes, arm, practice):
    natural = [
        (r, [v for v in rows if v["sample"] or "edge" in v]) for r, rows in episodes
    ]
    panel = [v for _, rows in episodes for v in rows if "tactics" in v]
    groups, result = pack(natural, "win" if arm == "win" else "joint")
    result["combat"] = metrics(panel)
    result.update(steps=0, maxerr=0.0, kl=0.0)
    if practice:
        groups = [
            (
                *item[:-1],
                item[-1] * 0.20 / 0.55 if item[0].is_combat.all() else item[-1],
            )
            for item in groups
        ]
        groups.extend(tactical(panel))
    if not (practice or result["distinct"] or result["informative"]):
        return result
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, a, coef in groups:
            y = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                result["maxerr"] = max(
                    result["maxerr"], float((y.detach() - z).abs().max())
                )
            delta = F.log_softmax(y, 1) - logp
            rho = delta.exp()
            loss = -coef * (w * torch.minimum(rho * a, rho.clamp(0.8, 1.2) * a)).sum()
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        result["kl"] = kl
        if not math.isfinite(kl) or result["maxerr"] > 0.0005:
            raise ValueError("replay mismatch")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        result["steps"] += 1
    return result


def train(arm, steps, jobs, label):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / label
    root.mkdir(parents=True, exist_ok=False)
    net = init()
    policy = root / "current"
    if net.export(policy) != identity(PRE):
        raise ValueError("changed initial policy")
    (root / "protocol.json").write_text(
        json.dumps(
            {"source": hashes(), "arm": arm, "steps": steps, "initial": identity(PRE)}
        )
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.001, eps=1e-6
    )
    with ThreadPoolExecutor(jobs) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(steps):
            clock = time.monotonic()
            start = net.export(policy)
            work = [
                (
                    policy,
                    h,
                    BASE + i * 8 + n,
                    s,
                    root / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: collect(*j), work))
            practice = arm == "practice" and i < 48
            status = update(net, opt, episodes, arm, practice)
            cells = {}
            for h in HEROES:
                cells[h] = {
                    k: sum(r[k] for r, _ in episodes if r["hero"] == h)
                    for k in ("floor", "joy", "cleared", "won", "acts", "cap", "steps")
                }
            item = dict(
                step=i + 1, start=start, practice=practice, cells=cells, **status
            )
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                [round(v["floor"] / 16, 2) for v in cells.values()],
                sum(v["acts"] for v in cells.values()),
                status["combat"]["clear_switch"],
                status["steps"],
                round(time.monotonic() - clock, 2),
                flush=True,
            )
            if (i + 1) % 16 == 0 or i + 1 == steps:
                checkpoint(net, root / f"step{i + 1}")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{steps}")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--label")
    args = p.parse_args()
    train(args.arm, args.steps, args.jobs, args.label or args.arm)
