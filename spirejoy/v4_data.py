"""Simulation-only generation. One fork per run, chosen by floor before play."""

import random
from pathlib import Path

from v2_env import ROLES, batch, load, run, store
from v2_train import digest

D = Path("runs/v4")
FORK = tuple(random.Random(4001).sample(range(26000000, 27000000), 32))
TRAIN = tuple(random.Random(4002).sample(range(27000000, 28000000), 64))
TEST = tuple(random.Random(4003).sample(range(28000000, 29000000), 1000))


def fork(role, i):
    seed = FORK[i]
    at = (3, 9, 16, 24)[i % 4]
    path = D / "fork" / f"{role}-{seed}.gz"
    if not path.exists():
        d = run(
            role,
            seed,
            soft=i % 3 == 0,
            fork=lambda p, _: p["type"] == 10 and p["floor"] >= at,
        )
        d["producer"] = digest(Path("net.e2ew"))
        d["agent"] = digest(Path("target/release/examples/build_agent"))
        store(path, d)
    d = load(path)
    return role, seed, len(d.get("siblings", []))


if __name__ == "__main__":
    batch(fork, [(c, i) for i in range(len(FORK)) for c in ROLES], 7)
