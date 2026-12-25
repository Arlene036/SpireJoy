"""Matched on-policy PPO with same-state combat interventions, sampled only in training."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import HEROES, identity
from g26_model import Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import pack
from g28_build import BIN
from g28_rollout import collect
from g28_train import metrics, tactical
from joyrm.curriculum29 import ARMS, local, phase
from v8_collect import digest

STEPS = 80
BASE = 119100000
PRE = Path("runs/g28/practice/step64")
OUT = Path("runs/g29")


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
        "GRAPH29_PLAN.md",
        "g29_train.py",
        "joyrm/curriculum29.py",
        BIN,
    )
    return {str(x): digest(Path(x)) for x in src}


def init():
    net = Scratch()
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    locks = json.loads(Path("results/graph28.json").read_text())["locks"]["practice"][
        "model"
    ]
    original = identity(PRE)
    if not torch.equal(net.edges, torch.tensor(COEFS["strong"])) or any(
        original[k] != locks[k] for k in ("build", "combat")
    ):
        raise ValueError("unexpected parent")
    return net


def update(net, opt, episodes, arm, stage):
    practice = arm != "win"
    natural = [
        (r, [v for v in rows if v["sample"] or "edge" in v]) for r, rows in episodes
    ]
    panel = [v for _, rows in episodes for v in rows if "tactics" in v]
    if practice:
        for r in panel:
            for v in r["tactics"]:
                v["value"] = local(v, arm)
    groups, result = pack(natural, stage)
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
            stage = phase(arm, i)
            status = update(net, opt, episodes, arm, stage)
            cells = {}
            for h in HEROES:
                cells[h] = {
                    k: sum(r[k] for r, _ in episodes if r["hero"] == h)
                    for k in ("floor", "joy", "cleared", "won", "acts", "cap", "steps")
                }
            item = dict(step=i + 1, start=start, phase=stage, cells=cells, **status)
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
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--label")
    args = p.parse_args()
    train(args.arm, args.steps, args.jobs, args.label or args.arm)
