"""One illustrative changed recommendation per hero and act, selected without outcomes."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

import g126_play as archive
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g76_train import read_net
from g120_train import replay
from g127_panel import rows
from g127_play import ARMS, folder
from g127_return import per_stream
from v8_collect import digest


@torch.no_grad()
def examples():
    torch.set_num_threads(1)
    words = {i: name(t) for i, (kind, t) in vocab().items() if kind == "card"}
    path = folder(ARMS["joint"])
    history = {
        (h, r["opening"]): r
        for h, items in archive.read("parent").items()
        for r in items
    }
    out = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g127_examples.py",
                path / "scratch.pt",
                archive.file("parent"),
                "results/graph127-transfer.json",
            )
        },
        "samples": [],
    }
    for part in ("act1", "act2"):
        data = list(rows(part))
        probs = {}
        for scale in [0, 1, 4]:
            net = read_net(path)
            net.edges.mul_(scale)
            probs[scale] = replay(net, data)[0]
        for h in HEROES:
            valid = [
                i
                for i, r in enumerate(data)
                if r["hero"] == h and probs[1][i].argmax() != probs[0][i].argmax()
            ]
            if not valid:
                continue
            # Median total variation among changed menus, in stable input order.
            i = sorted(valid, key=lambda j: abs(probs[1][j] - probs[0][j]).sum())[
                len(valid) // 2
            ]
            r = data[i]
            g = history[h, r["opening"]]
            _, floor, actions, _, _ = next(z for z in g["picks"] if z[4] == r["index"])
            cards = next(z[1] for z in g["context57"] if z[0] == r["index"])
            if not np.array_equal([v[0] for v in actions], r["cls_kind"]):
                raise ValueError("different action order")
            q = per_stream(r["results"]).mean(0)
            out["samples"].append(
                {
                    "hero": h,
                    "act": part,
                    "floor": floor,
                    "cards": Counter(cards),
                    "options": [
                        {
                            "name": words[x]
                            if kind == 17
                            else "SKIP"
                            if kind == 18
                            else str(kind),
                            "probabilities": [float(probs[a][i][j]) for a in (0, 1, 4)],
                            "progress": float(q[j, 0]),
                            "joint": float(q[j, 1]),
                        }
                        for j, (kind, x) in enumerate(actions)
                    ],
                }
            )
    return out


if __name__ == "__main__":
    Path("results/graph127-examples.json").write_text(encode(examples()) + "\n")
