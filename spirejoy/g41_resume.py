"""Replay Joy-only pretraining to restore Adam's moments without a teacher."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g27_graph import COEFS
from g27_train import update
from g31_fresh import collect, suppress_victory
from g40_fresh import OUT as OLD
from g40_fresh import PRETRAIN, SEED, START
from g40_restart import NEW, validate

OUT = Path("runs/g41")


def make():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    return net, opt


def jobs(i, root):
    return [
        (
            root / "current",
            h,
            START + i * 8 + n,
            s,
            root / f"{n}-{h}-{s}.bin",
            s == 1 and n % 2 == 0,
        )
        for n in range(8)
        for h in HEROES
        for s in (1, 2)
    ]


def require(net, path):
    weights = torch.load(path / "scratch.pt", map_location="cpu", weights_only=True)
    if weights.keys() != net.state_dict().keys() or any(
        not torch.equal(w, weights[k]) for k, w in net.state_dict().items()
    ):
        raise ValueError("state differs from replay")


def snapshot(net, opt, path):
    with path.open("xb") as f:
        torch.save({"policy": net.state_dict(), "adam": opt.state_dict()}, f)


def resume(workers):
    validate("fresh")
    net, opt = make()
    root = OUT / "replay"
    root.mkdir(parents=True, exist_ok=False)
    require(net, OLD / "fresh/step0")
    history = (OLD / "fresh/history.jsonl").read_text().splitlines()
    with ThreadPoolExecutor(workers) as pool:
        for i in range(PRETRAIN):
            row = json.loads(history[i])
            if net.export(root / "current") != row["start"]:
                raise ValueError(("pretrain differs", i))
            data = list(pool.map(lambda job: collect(*job, full=True), jobs(i, root)))
            stats = update(net, opt, suppress_victory(data), "joint")
            if any(row[k] != v for k, v in stats.items()):
                raise ValueError(("update differs", i, stats))
            if (i + 1) % 16 == 0:
                print(i + 1, flush=True)
    require(net, NEW["joy40"])
    if net.export(root / "current") != identity(NEW["joy40"]):
        raise ValueError("pretraining changed")
    snapshot(net, opt, root / "base.pt")


if __name__ == "__main__":
    resume(int(sys.argv[1]))
