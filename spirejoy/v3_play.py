"""Play an A10 simulation locally. Defaults to the model without retrieval."""

import argparse
import json

import torch

from panel import check
from v2_blind import deck
from v2_env import ROLES, store
from v3_data import D
from v3_eval import Player
from v3_memory import fit_memory


def agent(retrieval):
    player = Player(170, 0.14, 0.8)
    if retrieval:
        file = D / "memory170.json"
        if file.exists():
            memory = json.loads(file.read_text())
            assert memory["model"] == player.stamp and memory["rows"]
            player.memory = memory["rows"]
        else:
            player.memory = fit_memory(player.model)
            assert sorted(player.memory) == player.support
            file.write_text(json.dumps({"model": player.stamp, "rows": player.memory}))
    return player


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("seed", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--distilled",
        action="store_true",
        help="Use the development correction without retrieval",
    )
    modes.add_argument(
        "--retrieval",
        action="store_true",
        help="Enable experimental four-card route retrieval",
    )
    modes.add_argument(
        "--upside",
        action="store_true",
        help="Use the optimistic continuation objective without retrieval",
    )
    args = parser.parse_args()
    check()
    torch.set_num_threads(1)
    if args.distilled or args.upside:
        from v3_ablation import restore_distilled

        player = restore_distilled("upside" if args.upside else "distill")
    else:
        player = agent(args.retrieval)
    d = player.run(args.role, args.seed)
    path = (
        D
        / "play"
        / (
            "upside"
            if args.upside
            else "distill"
            if args.distilled
            else "credit"
            if args.retrieval
            else "neural"
        )
        / f"{args.role}-{args.seed}.gz"
    )
    store(path, d)
    print(d["outcome"], d["floor"], len(d["deck"]), deck(d["deck"]), path)
