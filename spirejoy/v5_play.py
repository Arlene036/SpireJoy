"""Run the trained construction Transformer and Instinct on one identical A10 start."""

import argparse

import torch

from v2_env import ROLES, run, store
from v4_train import actor, fingerprint
from v5_eval import ROOT
from v5_train import restore


def play(role, seed, version="V5"):
    root = ROOT
    if version == "V6-R":
        from v6_eval import ROOT as current
        from v6_scale import balanced

        root = current
    torch.set_num_threads(1)
    if version in ("V7", "V7i", "V7i-L2"):
        from v7_eval import ROOT as current
        from v7_train import restore as continuation

        root = current / version.lower()
        model = continuation(version.lower())
    else:
        model = restore() if version == "V5" else balanced()
    d = run(role, seed, actor(model), paired=True, observe=True)
    path = root / "play" / f"{role}-{seed}.gz"
    store(path, dict(d, policy=fingerprint(model)))
    for label, record in (("Instinct", d["reference"]), (version, d)):
        print(label, record["outcome"], record["floor"], len(record["deck"]))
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
    cli.add_argument(
        "--version", choices=("V5", "V6-R", "V7", "V7i", "V7i-L2"), default="V5"
    )
    args = cli.parse_args()
    print(play(args.role, args.seed, args.version))
