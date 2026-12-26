"""A10 paired PPO, optional combat practice and reproducible phase-two restarts."""

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import batch
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g32_train import rehearsal
from g37_credit import prepare, weight
from g37_train import hashes as prior_hashes
from g37_train import init_net as parent
from g37_train import restore, write_resume
from g38_build import BIN
from g38_design import (
    ARMS,
    BASE,
    OUT,
    PRE,
    STARTS,
    STEPS,
    assisted,
    ranking,
    temperature,
)
from g38_pairs import panel_targets
from g38_rollout import collect
from v8_collect import digest


def hashes():
    files = (
        "g38_build.py",
        "g38_design.py",
        "g38_pairs.py",
        "g38_rollout.py",
        "g38_train.py",
        "GRAPH38_PLAN.md",
        "results/graph37.json",
    )
    return {
        **prior_hashes(),
        **{k: digest(Path(k)) for k in files},
        "runner38": digest(BIN),
    }


def init_net():
    net = parent()
    prior = json.loads(Path("results/graph37.json").read_text())
    if (
        identity(PRE) != prior["locks"]["joint"]["model"]
        or prior["training"]["joint"]["protocol"]["start"]
        != json.loads(Path("results/graph36.json").read_text())["locks"]["joint"][
            "model"
        ]
    ):
        raise ValueError("unexpected parent")
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    return net


def scaled(z, types, temp):
    return torch.where((types == 10).reshape(-1, 1), z / temp, z)


def ranking_loss(logits, targets):
    i, h, l, w = zip(*targets, strict=True)
    delta = logits[list(i), list(l)] - logits[list(i), list(h)]
    return (torch.nn.functional.softplus(delta * 0.5) * logits.new_tensor(w)).mean()


def optimize(net, opt, episodes, arm, step):
    alpha = weight("course" if assisted(arm) else "joint", step)
    temp = temperature(arm, step)
    natural, panels, rows, extra, draft, policy = prepare(episodes, alpha)
    selected, pairs, monitor = panel_targets(natural, temp)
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
        temp=temp,
        pair_stats=monitor,
        pair_loss=0.0,
    )
    if arm == "win" and not (stats["informative"] or stats["distinct"]):
        return stats
    if assisted(arm):
        groups.extend(tactical(panels))
        groups.extend((*x[:-1], x[-1] * 0.30 / 0.12) for x in rehearsal(rows))
    ranking_batch = batch(selected) if selected and ranking(arm) else None
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, e, z, m, logp, old, w, a, coef in groups:
            y = scaled(net(b, e), b.dtype, temp).masked_fill(~m, -1e7)
            if epoch == 0:
                stats["error"] = max(
                    stats["error"], float((y.detach() - z).abs().max())
                )
            delta = y.log_softmax(1) - logp
            rho = delta.exp()
            loss = -coef * (w * torch.minimum(rho * a, rho.clamp(0.8, 1.2) * a)).sum()
            loss.backward()
            kl += float((-delta.detach() * old).sum()) * coef
        if ranking_batch is not None:
            b, e, z, m = ranking_batch
            raw = net(b, e)
            if epoch == 0:
                if not (b.dtype == 10).all():
                    raise ValueError("non-draft target")
                stats["error"] = max(
                    stats["error"], float(((raw.detach() / temp - z)[m]).abs().max())
                )
            aux = ranking_loss(raw, pairs)
            stats["pair_loss"] = float(aux.detach())
            (0.02 * aux).backward()
        stats["kl"] = kl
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
    net = init_net()
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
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
                    temperature(arm, i + 1),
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
            stats = optimize(net, opt, episodes, arm, i + 1)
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
