"""Matched no-graph rehearsal from the exact common combat warmup."""

import json
from pathlib import Path

import torch

from g26_eval import HEROES, encode
from g26_train import checkpoint
from g49_train import groups, read, reward
from g50_train import additions, stats
from g51_train import examples
from g52_play import BASE, check
from g52_train import soft, start, target, train, valid
from g53_screen import BASE as OUT
from v8_collect import digest


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net, _ = start()
    check(BASE / "combat")
    net.load_state_dict(torch.load(BASE / "combat/scratch.pt", weights_only=True))
    if net.link.count_nonzero():
        raise ValueError("previous graph gradient")
    net.edges.zero_()
    turns = list(examples("train"))
    for r in turns:
        q = r["pay"].astype(float)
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
            r["edge"] = [[0.0] * 10 for _ in range(r["n_classes"])]
            r["y"] = torch.tensor(
                target(reward(r, "strict").mean(0), r["cls_kind"]), dtype=torch.float32
            )
    src["no_graph"] = digest(Path(__file__))
    history = train(net, combat + draft, True, 5)
    if net.edges.count_nonzero() or net.link.count_nonzero():
        raise ValueError("failed intervention")
    p = OUT / "without"
    rec = {
        "key": "without",
        "weights": checkpoint(net, p),
        "tensor": digest(p / "scratch.pt"),
        "source": src,
        "history": history,
    }
    (p / "training.json").write_text(encode(rec))


if __name__ == "__main__":
    main()
