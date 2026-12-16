"""A10 single-run simulator with the simulation-only construction policy."""

import argparse

import torch

from v2_blind import deck
from v2_env import ROLES, run, store
from v4_data import D
from v4_train import actor, fingerprint, restore


def play(role, seed):
    torch.set_num_threads(1)
    model = restore()
    d = run(role, seed, actor(model), paired=True, observe=True)
    path = D / "play" / f"{role}-{seed}.gz"
    store(path, dict(d, policy=fingerprint(model)))
    for version, record in (("Instinct", d["reference"]), ("V4", d)):
        print(
            version,
            record["outcome"],
            record["floor"],
            len(record["deck"]),
            deck(record["deck"]),
        )
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=ROLES)
    p.add_argument("seed", type=int)
    args = p.parse_args()
    print(play(args.role, args.seed))
