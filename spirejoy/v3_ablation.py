"""Run the retrieval-free correction only on development seeds."""

from concurrent.futures import ThreadPoolExecutor

import torch

from panel import check
from v2_env import ROLES, load, store
from v2_train import digest
from v3_data import DEV, D
from v3_distill import Distilled


def restore_distilled(mode="distill"):
    agent = Distilled()
    file = D / f"{mode}.pt"
    record = torch.load(file, weights_only=True)
    assert agent.stamp == record["parent"]
    agent.correction.load_state_dict(record["weights"])
    agent.stamp += "-" + digest(file)
    return agent


if __name__ == "__main__":
    check()
    torch.set_num_threads(1)
    import sys

    mode = "upside" if "--upside" in sys.argv else "distill"
    agent = restore_distilled(mode)

    def one(case):
        c, s = case
        file = D / f"{mode}/dev/{c}-{s}.gz"
        if not file.exists():
            store(file, agent.run(c, s))
        d = load(file)
        assert d["stamp"] == agent.stamp
        return c, s, d["outcome"]

    with ThreadPoolExecutor(max_workers=7) as pool:
        for i, result in enumerate(
            pool.map(one, [(c, s) for s in DEV for c in ROLES]), 1
        ):
            print(i, result, flush=True)
