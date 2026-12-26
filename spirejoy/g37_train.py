"""A10 paired PPO, optional combat practice and reproducible phase-two restarts."""

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_train import checkpoint
from g27_train import pack
from g28_train import metrics, tactical
from g32_train import rehearsal
from g36_train import hashes as prior_hashes
from g36_train import init
from g37_credit import prepare, weight
from g37_design import ARMS, BASE, OUT, PRE, STARTS, STEPS
from g37_rollout import collect
from v8_collect import digest


def hashes():
    files = (
        "g36_train.py",
        "results/graph36.json",
        "g36_recover.py",
        "g37_credit.py",
        "g37_design.py",
        "g37_rollout.py",
        "g37_train.py",
        "GRAPH37_PLAN.md",
        "g32_probe.py",
        "g30_rollout.py",
        "joyrm/settled30.py",
    )
    return {**prior_hashes(), **{k: digest(Path(k)) for k in files}}


def init_net():
    net = init()
    prior = json.loads(Path("results/graph36.json").read_text())
    if (
        identity(PRE) != prior["locks"]["joint"]["model"]
        or prior["training"]["joint"]["protocol"]["start"]
        != json.loads(Path("results/graph35-fresh.json").read_text())["models"][
            "pretrain"
        ]
    ):
        raise ValueError("wrong phase-two lineage")
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    return net


def optimize(net, opt, episodes, arm, step):
    alpha = weight(arm, step)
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
    )
    if arm == "win" and not (stats["informative"] or stats["distinct"]):
        return stats
    if arm in ("drill", "course"):
        groups.extend(tactical(panels))
        groups.extend((*x[:-1], x[-1] * 0.30 / 0.12) for x in rehearsal(rows))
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
        if not math.isfinite(kl) or stats["error"] > 5e-4:
            raise ValueError("invalid replay")
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats


def write_resume(root, net, opt, i, logs):
    state = {
        "batch": i,
        "policy": net.state_dict(),
        "adam": opt.state_dict(),
        "logs": logs,
    }
    tmp = root / "resume.tmp"
    torch.save(state, tmp)
    tmp.replace(root / "resume.pt")


def restore(root, net, opt):
    x = torch.load(root / "resume.pt", map_location="cpu", weights_only=True)
    if len(x["logs"]) != x["batch"]:
        raise ValueError("invalid recovery position")
    net.load_state_dict(x["policy"])
    opt.load_state_dict(x["adam"])
    return x["logs"]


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
