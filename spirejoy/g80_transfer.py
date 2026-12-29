"""Factorial repeat at frozen states. Keep combat inputs and search worlds identical."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import encode
from g26_model import batch
from g79_eval import read
from g80_activation import probability
from g80_match import replay
from g80_play import ARMS, folder
from g80_train import read_net
from v8_collect import digest

STATES = Path("results/graph80-match.json")
CACHE = Path("runs/g80/fixed")
NETWORKS = ("win", "base", "prior", "bridge", "strict", "full", "bare")


def capture(workers):
    games = {(h, r["opening"]): r for h, rs in read("full").items() for r in rs}
    vocab = load_vocab()
    tasks = []
    for x in json.loads(STATES.read_text())["rows"]:
        h, k = x["hero"], x["card"]
        ids = [
            i
            for i, (kind, name) in vocab.items()
            if kind == "card" and name.removesuffix("_CARD") == k
        ]
        tasks.append((h, games[h, x["opening"]], k, ids))
    CACHE.mkdir(exist_ok=True)
    files = []
    with ThreadPoolExecutor(workers) as pool:
        for i, (row, old, new, hit) in enumerate(
            pool.map(partial(replay, capture=True), tasks)
        ):
            p = CACHE / f"{i}.npz"
            np.savez(p, **row, old=old, new=new, hit=hit)
            files.append(digest(p))
    (CACHE / "manifest.json").write_text(
        encode({"source": digest(STATES), "files": files})
    )


@torch.no_grad()
def score():
    torch.set_num_threads(1)
    meta = json.loads((CACHE / "manifest.json").read_text())
    locked = json.loads(STATES.read_text())
    if meta["source"] != digest(STATES) or locked["code"] != digest(
        Path("g80_match.py")
    ):
        raise ValueError("stale states")
    rows = []
    for i, file in enumerate(meta["files"]):
        p = CACHE / f"{i}.npz"
        if digest(p) != file:
            raise ValueError("changed input")
        with np.load(p, allow_pickle=False) as z:
            rows.append({k: v.item() if v.ndim == 0 else v for k, v in z.items()})
    if len(rows) != len(locked["rows"]) or not all(x["is_combat"] for x in rows):
        raise ValueError("wrong panel")
    b, e, _, mask = batch(rows)
    if e.any():
        raise ValueError("expect neutral combat inputs")
    scores = {}
    params = {}
    for k in NETWORKS:
        path = folder(ARMS[k])
        params[k] = digest(path / "scratch.pt")
        net = read_net(path).eval()
        raw = net(b, e)
        scores[k] = []
        for v, m, r, x in zip(raw, mask, rows, locked["rows"], strict=True):
            z = v[m].double().numpy()
            probs = [probability(z + a, r["hit"]) for a in (0, r["old"], r["new"])]
            if k == "bridge" and not np.allclose(
                probs,
                [x[t] for t in ("raw_p", "sampled_p", "new_p")],
                atol=5e-5,
                rtol=0,
            ):
                raise ValueError("simulator probabilities disagree")
            scores[k].append(probs)
    out = {
        "code": digest(Path(__file__)),
        "source": digest(STATES),
        "networks": params,
        "columns": ["unassisted", "old", "safe"],
        "scores": scores,
    }
    Path("results/graph80-transfer.json").write_text(encode(out) + "\n")
    print(len(rows), list(scores))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        capture(int(sys.argv[1]))
    else:
        score()
