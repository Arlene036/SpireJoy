"""A matched early training window varying only the frozen graph bias."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g38_design import BASE, OUT, PRE, STARTS, temperature
from g38_rollout import collect
from g38_train import hashes, init_net, optimize, restore, write_resume
from v8_collect import digest

LIMIT = 80


def protocol(scale):
    if scale not in (0, 4):
        raise ValueError(scale)
    return {
        "strength": scale,
        "steps": LIMIT,
        "start": identity(PRE),
        "driver": digest(Path(__file__)),
        "plan": digest(Path("GRAPH38_GRAPH.md")),
        "source": hashes(),
    }


def train(scale, workers, resume=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / f"factor{scale}"
    root.mkdir(exist_ok=resume)
    net = init_net()
    if net.edges.requires_grad:
        raise ValueError("graph must be fixed")
    net.edges.mul_(scale)
    init = net.export(root / "current")
    if any(init[k] != identity(PRE)[k] for k in ("build", "combat")):
        raise ValueError("not the same initialization")
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    params = protocol(scale)
    p = root / "protocol.json"
    if resume:
        if json.loads(p.read_text()) != params or (root / "complete.json").exists():
            raise ValueError("protocol changed or already done")
        logs = restore(root, net, opt)
    else:
        p.write_text(encode(params))
        logs = []
        write_resume(root, net, opt, 0, logs)
    with ThreadPoolExecutor(workers) as pool:
        for i in range(len(logs), LIMIT):
            t = temperature("rank", i + 1)
            before = net.export(root / "current")
            if before["edges"] != init["edges"] or t != 3:
                raise ValueError("wrong intervention")
            jobs = [
                (
                    root / "current",
                    h,
                    BASE + STARTS * i + n,
                    s,
                    root / f"{h}-{n}-{s}.bin",
                    s == 1,
                    t,
                )
                for n in range(STARTS)
                for h in HEROES
                for s in (1, 2)
            ]
            paths = list(pool.map(lambda j: collect(*j), jobs))
            if any(g["cap"] for g, *_ in paths):
                raise ValueError("capped natural run")
            metrics = optimize(net, opt, paths, "rank", i + 1)
            logs.append(
                encode(
                    {
                        "batch": i + 1,
                        "start": before,
                        "counts": metrics,
                        "wins": sum(g["won"] for g, *_ in paths),
                    }
                )
            )
            write_resume(root, net, opt, i + 1, logs)
            print(
                i + 1, metrics["pair_stats"].get("pairs"), metrics["error"], flush=True
            )
    final = checkpoint(net, root / f"step{LIMIT}")
    if protocol(scale) != params or final["edges"] != init["edges"]:
        raise ValueError("mismatched intervention")
    (root / "history.jsonl").write_text("\n".join(logs) + "\n")
    (root / "complete.json").write_text(encode(final))


if __name__ == "__main__":
    train(int(sys.argv[1]), int(sys.argv[2]), "--resume" in sys.argv)
