"""Matched end-to-end policy comparisons with optional extended settlement."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g30_rollout import BASE, OUT, PRE, STEPS, collect, phase
from g30_train import hashes as parent_hashes
from g30_train import init
from joyrm.curriculum29 import local
from v8_collect import digest


def hashes():
    return {
        **parent_hashes(),
        **{f: digest(Path(f)) for f in ("g30_pair.py", "GRAPH30_PAIR_PLAN.md")},
    }


def rank_loss(logits, advantages, legal):
    """One normalized sum per group. Mask both ends before evaluating the loss."""
    n = legal.sum(1)
    if (n < 2).any():
        raise ValueError("ranking requires multiple actions")
    valid = legal[:, :, None] & legal[:, None, :]
    gaps = (
        (advantages[:, :, None] - advantages[:, None, :])
        .clamp_min(0)
        .masked_fill(~valid, 0)
    )
    relative = (logits[:, None, :] - logits[:, :, None]).masked_fill(~valid, 0)
    return (
        (gaps * torch.nn.functional.softplus(relative)).sum((1, 2)) / (n * (n - 1) / 2)
    ).sum()


def optimize(net, opt, episodes, stage):
    natural = [
        (r, [v for v in rows if v["sample"] or "edge" in v]) for r, rows in episodes
    ]
    panel = [v for _, rows in episodes for v in rows if "tactics" in v]
    for row in panel:
        for v in row["tactics"]:
            v["value"] = local(v, "delayed")
    groups, result = pack(natural, stage)
    result.update(steps=0, maxerr=0.0, kl=0.0, combat=metrics(panel))
    groups = [
        (*g[:-1], g[-1] * 0.20 / 0.55 if g[0].is_combat.all() else g[-1])
        for g in groups
    ]
    standard = len(groups)
    groups.extend(tactical(panel))
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for i, (b, e, z, m, logp, old, w, a, coef) in enumerate(groups):
            y = net(b, e).masked_fill(~m, -1e7)
            if not epoch:
                result["maxerr"] = max(
                    result["maxerr"], float((y.detach() - z).abs().max())
                )
            delta = y.log_softmax(1) - logp
            if i >= standard:
                loss = coef * rank_loss(y, a, m)
            else:
                rho = delta.exp()
                loss = (
                    -coef * (w * torch.minimum(rho * a, rho.clamp(0.8, 1.2) * a)).sum()
                )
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


def train():
    arm, steps, jobs, label = "settled", STEPS, 4, "rank"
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
            {"source": hashes(), "arm": label, "steps": steps, "initial": identity(PRE)}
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
            episodes = list(pool.map(lambda j: collect(*j, arm=arm), work))
            stage = phase(arm, i)
            status = optimize(net, opt, episodes, stage)
            forks = [r["tactics"] for _, rs in episodes for r in rs if "tactics" in r]
            status["combat"].update(
                hard=sum(int(tt[0]["hard"]) for tt in forks),
                extended=sum(o["extended"] for tt in forks for o in tt),
                hard_switch=sum(
                    int(tt[0]["hard"] and len({o["clear"] for o in tt}) > 1)
                    for tt in forks
                ),
            )
            status["seconds"] = time.monotonic() - clock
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
    train()
