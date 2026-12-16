"""Run the trained construction Transformer and Instinct on one identical A10 start."""

import argparse

import torch

from v2_env import ROLES, run, store
from v4_train import actor, fingerprint
from v5_eval import ROOT
from v5_train import restore


def play(role, seed):
    torch.set_num_threads(1)
    model = restore()
    d = run(role, seed, actor(model), paired=True, observe=True)
    path = ROOT / "play" / f"{role}-{seed}.gz"
    store(path, dict(d, policy=fingerprint(model)))
    for version, record in (("Instinct", d["reference"]), ("V5", d)):
        print(version, record["outcome"], record["floor"], len(record["deck"]))
        print(
            ", ".join(
                name + ("+" if upgraded else "") for name, upgraded in record["deck"]
            )
        )
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("seed", type=int)
    args = cli.parse_args()
    print(play(args.role, args.seed))
