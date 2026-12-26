"""Equal-action indifference control for the same conditional-readout network."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES
from g49_train import groups, read, reward
from g50_train import additions, stats
from g51_train import examples
from g52_play import BASE, check
from g52_train import save, soft, start, train, valid
from v8_collect import digest


def equal_action(q):
    return soft(np.asarray(q, float) / 0.015)


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, _ = start()
    check(BASE / "combat")
    net.load_state_dict(torch.load(BASE / "combat/scratch.pt", weights_only=True))
    turns = list(examples("train"))
    for r in turns:
        q = np.asarray(r["pay"], float)
        top = (q == q.max()).astype(float)
        r["y"] = torch.tensor(
            0.65 * soft(q / 18.0) + 0.35 * top / top.sum(), dtype=torch.float32
        )
    combat = [
        [r for r in turns if r["hero"] == h and (r["dtype"] == 1) == main]
        for main in (True, False)
        for h in HEROES
    ]
    stock, meta = read("train")
    draft = groups(
        [r for r in stock + additions() if r["dtype"] == 10 and valid(r["cls_kind"])]
    )[2:]
    src = json.loads((BASE / "split/training.json").read_text())["source"]
    if (
        src["warm"] != digest(BASE / "combat/scratch.pt")
        or src["stock"] != meta["manifest"]
        or src["late"] != stats(draft[0] + draft[1])
        or src["groups"] != list(map(len, combat))
    ):
        raise ValueError("different practice data")
    for group in draft:
        for r in group:
            r["y"] = torch.tensor(
                equal_action(reward(r, "strict").mean(0)), dtype=torch.float32
            )
    src["equal_action"] = digest(Path(__file__))
    save(net, "equal", train(net, combat + draft, True, 5), src)


if __name__ == "__main__":
    main()
