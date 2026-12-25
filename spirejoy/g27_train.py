"""Two towers and shared graph projection. Integrate exact menu expectations into PPO."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from g26_eval import identity
from g26_model import Scratch, batch
from g26_play import HEROES
from g26_train import checkpoint
from g27_build import BIN
from g27_rollout import OUT, PRE, collect
from joyrm.scratch27 import reward, stage
from v8_collect import digest

BASE = 117100000
STEPS = 48
SOURCES = (
    "g27_train.py",
    "g27_rollout.py",
    "g27_build.py",
    "joyrm/scratch27.py",
    "g26_model.py",
    "g26_train.py",
    "v9_score.py",
    "GRAPH27_PLAN.md",
)


def hashes():
    return {str(p): digest(Path(p)) for p in (*SOURCES, BIN)}


def center(q, old):
    return q - (q * old).sum(dim=1, keepdim=True)


def pack(episodes, phase):
    groups = [[], [], []]
    stats = {
        "sweeps": 0,
        "options": 0,
        "distinct": 0,
        "winning_options": 0,
        "informative": 0,
    }
    for (x, rows), (y, rows2) in zip(episodes[::2], episodes[1::2], strict=True):
        if (
            x["hero"] != y["hero"]
            or x["opening"] != y["opening"]
            or x["stream"] == y["stream"]
        ):
            raise ValueError("unpaired trajectories")
        adv = reward(x, phase) - reward(y, phase)
        stats["informative"] += int(adv != 0)
        for path, v in ((rows, adv), (rows2, -adv)):
            for r in path:
                group = 2 if r["is_combat"] else 0 if "edge" in r else 1
                groups[group].append((r, v))
    batches = []
    for group, entries in enumerate(groups):
        entries.sort(key=lambda pair: pair[0]["n_tok"])
        for offset in range(0, len(entries), 48):
            rows, adv = zip(*entries[offset : offset + 48], strict=True)
            b, edge, z, m = batch(rows)
            logp = F.log_softmax(z, 1)
            old = logp.exp()
            # Each row contributes once. For swept menus, integrate over the
            # old distribution instead of using the sampled action estimator.
            w = F.one_hot(torch.tensor([r["a"] for r in rows]), z.shape[1]).float()
            a = torch.tensor(adv, dtype=torch.float32)[:, None].expand_as(z).clone()
            for i, r in enumerate(rows):
                if "branches" in r:
                    outcomes = r["branches"]
                    q = torch.tensor([reward(g, phase) for g in outcomes])
                    n = len(q)
                    if n != r["n_classes"]:
                        raise ValueError("incomplete menu")
                    w[i] = old[i]
                    a[i] = 0.0
                    a[i, :n] = center(q[None, :], old[i : i + 1, :n])[0]
                    stats["sweeps"] += 1
                    stats["options"] += n
                    stats["distinct"] += int(float(q.max() - q.min()) > 1e-8)
                    stats["winning_options"] += sum(g["won"] for g in outcomes)
            batches.append(
                (
                    b,
                    edge,
                    z,
                    m,
                    logp,
                    old,
                    w,
                    a,
                    [0.3, 0.15, 0.55][group] / len(entries),
                )
            )
    return batches, stats


def update(net, opt, episodes, phase):
    batches, stats = pack(episodes, phase)
    stats.update(maxerr=0.0, steps=0, kl=0.0)
    if not (stats["informative"] or stats["distinct"]):
        return stats
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, edge, z, m, logp, old, w, a, coef in batches:
            y = net(b, edge).masked_fill(~m, -1e7)
            if not k:
                stats["maxerr"] = max(
                    stats["maxerr"], float((y.detach() - z).abs().max())
                )
            diff = F.log_softmax(y, 1) - logp
            ratio = diff.exp()
            loss = (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            )
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def load_start():
    net = Scratch()
    pre = json.loads(Path("results/graph26.json").read_text())
    if pre["locks"]["pre"]["model"] != identity(PRE):
        raise ValueError("unverified midpoint")
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    return net


def train(arm, label, steps, jobs):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=False)
    net = load_start()
    policy = folder / "current"
    if net.export(policy) != identity(PRE):
        raise ValueError("checkpoint does not match randomized self-play reference")
    meta = {"arm": arm, "source": hashes(), "start": identity(PRE), "steps": steps}
    (folder / "protocol.json").write_text(json.dumps(meta))
    opt = torch.optim.Adam(
        [
            {"params": [p for k, p in net.named_parameters() if k != "edges"]},
            {"params": [net.edges], "lr": 0.005},
        ],
        lr=0.001,
        eps=1e-6,
    )
    with ThreadPoolExecutor(jobs) as pool, (folder / "history.jsonl").open("w") as log:
        for i in range(steps):
            clock = time.monotonic()
            phase = stage(arm, i)
            start = net.export(policy)
            work = [
                (
                    policy,
                    h,
                    BASE + i * 8 + n,
                    s,
                    folder / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: collect(*j), work))
            elapsed = time.monotonic() - clock
            stat = update(net, opt, episodes, phase)
            cells = {}
            for h in HEROES:
                items = [x for x, _ in episodes if x["hero"] == h]
                cells[h] = {
                    k: sum(x[k] for x in items)
                    for k in ("floor", "acts", "won", "cap", "fights", "cleared", "joy")
                }
            record = dict(
                step=i + 1,
                phase=phase,
                start=start,
                cells=cells,
                edges=net.edges.tolist(),
                **stat,
            )
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                phase,
                [round(c["floor"] / 16, 2) for c in cells.values()],
                [c["acts"] for c in cells.values()],
                sum(c["won"] for c in cells.values()),
                stat["options"],
                stat["steps"],
                round(elapsed, 2),
                round(time.monotonic() - clock, 2),
                flush=True,
            )
            if (i + 1) % 16 == 0 or i + 1 == steps:
                checkpoint(net, folder / f"step{i + 1}")
    (folder / "complete.json").write_text(json.dumps(identity(folder / f"step{steps}")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("curriculum", "strict", "win"))
    parser.add_argument("--label")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    train(args.arm, args.label or args.arm, args.steps, args.jobs)
