"""Validate a same-budget win-only baseline from random initialization."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, encode, identity
from g26_model import SEED, Scratch
from g27_graph import COEFS
from g27_train import update
from g31_fresh import ROOT, collect, sources
from g31_rollout import BASE, STEPS


def main(workers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    results = {
        "source": sources(),
        "initial": identity(ROOT / "step0"),
        "runs": 0,
        "wins": 0,
        "sweeps": 0,
        "options": 0,
        "winning_options": 0,
        "steps": 0,
    }
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        folder = Path(tmp)
        if net.export(folder) != results["initial"]:
            raise ValueError("random initialization differs")
        for i in range(STEPS):
            jobs = [
                (
                    folder,
                    h,
                    BASE + 8 * i + n,
                    s,
                    folder / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda x: collect(*x), jobs))
            stats = update(net, opt, episodes, "win")
            results["runs"] += len(episodes)
            results["wins"] += sum(g["won"] for g, _ in episodes)
            for k in ("sweeps", "options", "winning_options", "steps"):
                results[k] += stats[k]
            if stats["steps"] or net.export(folder) != results["initial"]:
                raise ValueError("non-null win baseline, evaluate separately")
            if i % 16 == 15:
                print(i + 1, results["runs"], flush=True)
    Path("results/graph31-null.json").write_text(encode(results) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
