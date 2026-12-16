"""One uniform intervention per eligible seed and its complete paired continuations."""

import random

from v2_env import ROLES, ROOT, batch, load, run, store

TRAIN = tuple(random.Random(24015).sample(range(15000000, 16000000), 256))


def branch(role, i):
    seed = TRAIN[i]
    at = (4, 13, 22, 30)[i % 4]
    f = ROOT / "fork" / f"{role}-{seed}.gz"
    if not f.exists():
        d = run(
            role,
            seed,
            soft=i % 3 == 0,
            fork=lambda p, path: p["type"] == 10 and p["floor"] >= at,
        )
        store(f, d)
    return role, seed, len(load(f).get("siblings", []))


if __name__ == "__main__":
    import sys

    batch(
        branch,
        [(c, i) for i in range(int(sys.argv[1])) for c in ROLES],
        int(sys.argv[2]),
    )
