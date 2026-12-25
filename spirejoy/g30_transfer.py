"""Matched public inputs. Turn the graph off and measure retained preference and policy entropy."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g26_eval import HEROES, STREAM, encode
from g26_model import Scratch
from g29_transfer import group, inspect
from g30_eval import POLICIES, PRE, SUBSET, lock
from g30_rollout import collect


def sample(job):
    tmp, h, opening = job
    _, rows = collect(PRE, h, opening, STREAM, tmp / f"{h}-{opening}.bin")
    return [r for r in rows if r["sample"] or "edge" in r]


def main():
    torch.set_num_threads(1)
    models = {}
    for k, folder in POLICIES.items():
        net = Scratch()
        net.load_state_dict(
            torch.load(folder / "scratch.pt", map_location="cpu", weights_only=True)
        )
        models[k] = net.eval()
    result = {"locks": {k: lock(k) for k in POLICIES}}
    for h in HEROES:
        with TemporaryDirectory() as folder, ThreadPoolExecutor(3) as pool:
            groups = pool.map(sample, [(Path(folder), h, s) for s in SUBSET])
            rows = [row for group_rows in groups for row in group_rows]
        result[h] = {
            t: inspect([r for r in rows if group(r) == t], models)
            for t in ("draft", "build", "combat")
        }
        print(h, result[h]["draft"]["settled"], flush=True)
    Path("results/graph30-transfer.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
