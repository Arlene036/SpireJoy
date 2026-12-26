"""A10 paired PPO, optional combat practice and reproducible phase-two restarts."""

import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g32_train import rehearsal
from g37_credit import prepare
from g37_train import restore, write_resume
from g38_train import hashes as prior_hashes
from g39_bank import bank
from g39_build import BIN
from g39_drill import drill
from g39_model import Context
from g39_rollout import collect
from g40_balance import balance
from g40_bank import bank as late_bank
from g40_build import BIN as LATE_BIN
from g40_design import (
    ARMS,
    BASE,
    CE,
    HOLD,
    N_BOSS,
    OUT,
    PRE,
    STARTS,
    STEPS,
    SUFFIX,
    assisted,
    weight,
)
from g40_late import pairs
from g40_late import run as sample
from v8_collect import digest


def hashes():
    files = (
        "g40_build.py",
        "g40_design.py",
        "g40_bank.py",
        "g40_train.py",
        "g40_balance.py",
        "g40_late.py",
        "results/graph39.json",
        "GRAPH40_PLAN.md",
        "runs/g39/bank.json",
        "g39_build.py",
        "g39_design.py",
        "g39_bank.py",
        "g39_drill.py",
        "g39_model.py",
        "g39_rollout.py",
        "g39_train.py",
        "joyrm/finish39.py",
        "joyrm/hard35.py",
        "GRAPH39_PLAN.md",
        "results/graph38.json",
        str(OUT / "bank.json"),
    )
    return {
        **prior_hashes(),
        **{k: digest(Path(k)) for k in files},
        "runner40": digest(LATE_BIN),
        "runner39": digest(BIN),
    }


def init_net(arm):
    net = Context(False)
    missing, unexpected = net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True),
        strict=False,
    )
    if missing or unexpected:
        raise ValueError("unexpected parent")
    return net


def optimize(net, opt, episodes, arm, step, drills, samples):
    alpha = weight(arm, step)
    extra_rows = [r for rows, _ in drills for r in rows]
    track = sum((v for _, v in drills), Counter())
    natural, panels, rows, extra, draft, policy = prepare(episodes, alpha)
    groups, stats = pack(natural, "win" if arm == "win" else "joint")
    stats.update(
        steps=0,
        error=0.0,
        kl=0.0,
        policy=policy,
        combat=metrics(panels),
        extra=extra,
        draft=draft,
        alpha=alpha,
        drill=dict(track),
    )
    ce, stats["balance"] = balance(natural, alpha, arm)
    suffix, stats["suffix"] = pairs(samples, alpha)
    if arm == "win" and not (stats["informative"] or stats["distinct"]):
        return stats
    if assisted(arm):
        groups.extend(tactical(panels))
        groups.extend((*x[:-1], x[-1] * 0.30 / 0.12) for x in rehearsal(rows))
    if assisted(arm):
        groups.extend((*x[:-1], x[-1] * 0.45 / 0.12) for x in rehearsal(extra_rows))
    if arm == "late":
        batches, detail = pack(suffix, "joint")
        stats["suffix"]["signal"] = detail["informative"]
        groups.extend((*x[:-1], x[-1] * SUFFIX) for x in batches)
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
            rho = delta.exp()
            loss = -coef * (w * torch.minimum(rho * a, rho.clamp(0.8, 1.2) * a)).sum()
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        stats["kl"] = kl
        if ce is not None and arm in ("flat", "fork", "late"):
            b, e, z, m, target = ce
            y = net(b, e).masked_fill(~m, -1e7)
            if epoch == 0:
                stats["error"] = max(
                    stats["error"], float((y.detach() - z).abs().max())
                )
            loss = -CE * (target * y.log_softmax(1)).sum(1).mean()
            loss.backward()
        if not math.isfinite(kl) or stats["error"] > 5e-4:
            raise ValueError("invalid replay")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def train(arm, workers, resume=False):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bank_data = bank()
    suffixes = {h: s[:-HOLD] for h, s in late_bank().items()}
    net = init_net(arm)
    opt = torch.optim.Adam(
        [
            {
                "params": [
                    p for p in net.parameters() if p.requires_grad and p is not net.link
                ]
            },
            {"params": [net.link], "lr": 0.003},
        ],
        lr=0.00065,
        eps=1e-6,
    )
    root = OUT / arm
    root.mkdir(parents=True, exist_ok=resume)
    current = root / "current"
    origin = net.export(current)
    if origin != identity(PRE):
        raise ValueError("wrong initial policy")
    source = hashes()
    config = {"start": origin, "source": source, "arm": arm, "steps": STEPS}
    path = root / "protocol.json"
    if resume:
        if (root / "complete.json").exists() or json.loads(path.read_text()) != config:
            raise ValueError("completed job or changed protocol")
        logs = restore(root, net, opt)
    else:
        path.write_text(json.dumps(config))
        logs = []
        write_resume(root, net, opt, 0, logs)
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("w") as f:
        for row in logs:
            print(row, file=f, flush=True)
        for i in range(len(logs), STEPS):
            t = time.monotonic()
            start = net.export(current)
            jobs = [
                (
                    current,
                    h,
                    BASE + STARTS * i + n,
                    s,
                    root / f"{h}-{n}-{s}.bin",
                    s == 1,
                    True,
                )
                for n in range(STARTS)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: collect(*j), jobs))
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
                raise ValueError("incomplete natural path")
            samples = [
                (current, h, bank_data[h][256 + i * N_BOSS + j], root / f"{h}-{j}.boss")
                for h in HEROES
                for j in range(N_BOSS)
            ]
            drills = list(pool.map(drill, samples))
            tails = list(
                pool.map(
                    sample,
                    [
                        (
                            current,
                            h,
                            suffixes[h][i % len(suffixes[h])],
                            2 * i + j,
                            root / f"late-{h}-{j}.bin",
                        )
                        for h in HEROES
                        for j in (1, 2)
                    ],
                )
            )
            stats = optimize(net, opt, episodes, arm, i + 1, drills, tails)
            stats["norm"] = float(net.link.detach().norm())
            row = json.dumps(
                dict(
                    step=i + 1,
                    start=start,
                    seconds=time.monotonic() - t,
                    cells=cells,
                    **stats,
                ),
                allow_nan=False,
            )
            logs.append(row)
            print(row, file=f, flush=True)
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
            write_resume(root, net, opt, i + 1, logs)
            print(
                i + 1,
                [round(v["floor"] / (2 * STARTS), 2) for v in cells.values()],
                sum(v["acts"] for v in cells.values()),
                stats["extra"].get("used", 0),
                round(time.monotonic() - t, 2),
                flush=True,
            )
    if hashes() != source:
        raise ValueError("sources changed")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{STEPS}")))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), "--resume" in sys.argv)
