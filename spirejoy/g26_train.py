"""End-to-end two-tower PPO from random weights, with paired same-start baselines."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from g26_model import CONFIG, SEED, Scratch, batch
from g26_play import HEROES, OUT, play
from joyrm.scratch26 import reward
from v8_collect import digest


def schedule(arm, step, switch):
    if arm == "two":
        return "pretrain" if step < switch else "joint"
    if arm in ("joint", "win"):
        return arm
    raise ValueError(arm)


def stats(rows):
    return {
        h: {
            k: float(np.mean([g[k] for g in rows if g["hero"] == h]))
            for k in ("floor", "joy", "won", "steps", "cap", "fights")
        }
        for h in HEROES
    }


def pairs(episodes, phase):
    # Two independent actions streams for the same hero and opening.
    groups = [[], [], []]
    diffs = []
    for a, b in zip(episodes[::2], episodes[1::2], strict=True):
        if (a[0]["seed"], a[0]["hero"]) != (b[0]["seed"], b[0]["hero"]) or a[0][
            "stream"
        ] == b[0]["stream"]:
            raise ValueError("unpaired self-play")
        u, v = (reward(phase, bool(g["won"]), g["joy"]) for g, _ in (a, b))
        diffs.append(u - v)
        for (_, rows), adv in ((a, u - v), (b, v - u)):
            for r in rows:
                j = 2 if r["is_combat"] else (0 if "edge" in r else 1)
                groups[j].append((r, adv))
    return groups, float(np.std(diffs)), sum(x != 0 for x in diffs)


def train_step(net, optimizer, episodes, phase, epochs):
    groups, sigma, active = pairs(episodes, phase)
    result = {
        "counts": [len(g) for g in groups],
        "informative_pairs": active,
        "spread": sigma,
    }
    if not active:
        return result
    packed = []
    for j, group in enumerate(groups):
        group.sort(key=lambda a: a[0]["n_tok"])
        for k in range(0, len(group), 48):
            rows, adv = zip(*group[k : k + 48], strict=True)
            b, e, z, m = batch(rows)
            act = torch.tensor([r["a"] for r in rows], dtype=torch.long)[:, None]
            # Fixed scale keeps the win and quality terms on the same units across phases.
            packed.append(
                (
                    b,
                    e,
                    z,
                    m,
                    act,
                    torch.tensor(adv, dtype=torch.float32),
                    [0.30, 0.15, 0.55][j] / len(group),
                )
            )
    metrics = []
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        maxerr = 0.0
        total = 0.0
        kl = 0.0
        for b, e, z, m, act, adv, weight in packed:
            y = net(b, e).masked_fill(~m, -1e7)
            if epoch == 0:
                maxerr = max(maxerr, float((y.detach() - z).abs().max()))
            old = F.log_softmax(z, 1)
            new = F.log_softmax(y, 1)
            diff = new - old
            ratio = diff.gather(1, act).squeeze(1).exp()
            objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            loss = -weight * objective.sum()
            loss.backward()
            total += float(loss.detach())
            kl += float((old.exp() * -diff.detach()).sum()) * weight
        if epoch == 0:
            if maxerr > 0.0005:
                raise ValueError(("off-policy replay", maxerr))
            result["logit_error"] = maxerr
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 0.5, error_if_nonfinite=True
            )
        )
        metrics.append([total, kl, norm])
        if not math.isfinite(total):
            raise ValueError("bad PPO objective")
        if kl > 0.012:
            break
        optimizer.step()
    result["epochs"] = metrics
    return result


def checkpoint(net, folder):
    hashes = net.export(folder)
    (folder / "off.json").write_text(json.dumps({"coefficients": [0.0] * 10}))
    torch.save(net.state_dict(), folder / "scratch.pt")
    return hashes


def train(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    root = OUT / args.label
    root.mkdir(parents=True, exist_ok=False)
    net = Scratch()
    digest0 = checkpoint(net, root / "init")
    conf = {
        "init": digest0,
        "config": CONFIG.to_dict(),
        "nparams": sum(p.numel() for p in net.parameters()),
        "args": vars(args),
        "seed": SEED,
        "source": {
            k: digest(Path(k))
            for k in (
                "g26_train.py",
                "g26_model.py",
                "g26_play.py",
                "joyrm/scratch26.py",
                "g26_build.py",
                "knowledge/scratch26.rs",
            )
        },
    }
    (root / "protocol.json").write_text(json.dumps(conf, indent=2))
    optimizer = torch.optim.Adam(
        [
            {"params": [p for k, p in net.named_parameters() if k != "edges"]},
            {"params": [net.edges], "lr": args.lr * 5},
        ],
        lr=args.lr,
        eps=1e-6,
    )
    with (
        ThreadPoolExecutor(args.jobs) as pool,
        (root / "updates.jsonl").open("w") as log,
    ):
        for i in range(args.steps):
            phase = schedule(args.arm, i, args.switch)
            policy = root / "current"
            start = net.export(policy)
            jobs = [
                (
                    policy,
                    h,
                    116100000 + i * args.pairs + n,
                    s,
                    "train",
                    root / f"{h}-{n}-{s}.bin",
                )
                for n in range(args.pairs)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: play(*j), jobs))
            status = stats([g for g, _ in episodes])
            wins = sum(g["won"] for g, _ in episodes)
            rec = train_step(net, optimizer, episodes, phase, args.epochs)
            row = dict(
                step=i + 1,
                phase=phase,
                start=start,
                stats=status,
                wins=wins,
                edges=net.edges.tolist(),
                **rec,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                phase,
                wins,
                [round(v["floor"], 2) for v in status.values()],
                [round(v["joy"], 3) for v in status.values()],
                rec["counts"],
                rec.get("logit_error"),
                flush=True,
            )
            if i + 1 == args.switch:
                checkpoint(net, root / "pre")
            if (i + 1) % 8 == 0:
                checkpoint(net, root / "recent")
    final = checkpoint(net, root / "final")
    (root / "complete.json").write_text(json.dumps(final))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--arm", choices=("two", "joint", "win"), default="two")
    for name, v in {
        "threads": 2,
        "jobs": 4,
        "pairs": 8,
        "steps": 32,
        "switch": 16,
        "epochs": 3,
    }.items():
        ap.add_argument("--" + name, type=int, default=v)
    ap.add_argument("--lr", type=float, default=0.002)
    train(ap.parse_args())
