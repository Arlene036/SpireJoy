"""Replay every joint-policy draft. Diagnose all offered cards after evaluation."""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import STREAM, encode
from g33_fixed import prob
from g44_fixed import predict
from g45_train import bias
from g47_fixed import policies
from g50_check import changes
from g50_eval import lock, read
from g50_play import collect, policy
from v8_collect import digest
from v9_data import decode


def trace(record):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows"
        _, g, *_ = collect(
            "sequence50", record["hero"], record["opening"], STREAM, save=path
        )
        if (
            g["picks"] != record["picks"]
            or g["floor"] != record["floor"]
            or g["end"] != record["steps"]
        ):
            raise ValueError("factual replay changed")
        menus = {p[-1]: p for p in g["picks"]}
        graph = {p[0]: p[4] for p in g["kg"]}
        result = []
        for row in decode(path):
            if row["dtype"] != 10 or row["n_classes"] < 2:
                continue
            i = row["index"]
            if row["a"] != menus[i][3] or row["n_classes"] != len(menus[i][2]):
                raise ValueError("missing option")
            row.update(edge=graph[i], candidates=menus[i][2])
            result.append(row)
        return result


def reference(rows):
    for r, x in zip(rows, predict(rows, policy("sequence50")[1]), strict=True):
        r["baseline"] = x.astype(np.float32)
    return policies(rows, ["rank47"])["rank47"]


def compare(rows, vocab):
    base = reference(rows)
    muted = [dict(r, edge=np.zeros_like(r["edge"])) for r in rows]
    no_graph = reference(muted)
    a, b, c = (changes(rows, "sequence", scale) for scale in (0.0, 1.0, 16.0))
    stats = defaultdict(list)
    error = 0.0
    for j, r in enumerate(rows):
        z = base[j] + b[j]
        error = max(error, float(abs(z - r["logits"]).max()))
        if not np.isfinite(z).all() or error > 5e-4:
            raise ValueError("score mismatch")
        logits = {
            "off": no_graph[j] + a[j],
            "base": base[j],
            "mute": base[j] + a[j],
            "on": z,
            "scale50": base[j] + 4 * b[j],
            "x16": base[j] + c[j],
        }
        cards = [
            vocab[i][1].removesuffix("_CARD") if k == 17 else None
            for k, i in r["candidates"]
        ]
        g = bias(r)
        for name in set(cards) - {None}:
            mask = np.array([x == name for x in cards])
            others = np.array([x not in (name, None) for x in cards])
            sign = 0
            if others.any():
                diff = g[mask].max() - g[others].max()
                sign = int(diff > 1e-6) - int(diff < -1e-6)
            row = {
                "chosen": int(cards[r["a"]] == name),
                "positive": int(sign > 0),
                "negative": int(sign < 0),
                "features": int(np.any(np.asarray(r["edge"])[mask])),
            }
            for k, l in logits.items():
                row[k] = float(prob(l)[mask].sum())
                row[k + "_first"] = int(mask[l.argmax()])
            row["gap"] = float(z.max() - z[mask].max())
            stats[name].append(row)
    return {
        "menus": len(rows),
        "error": error,
        "cards": {
            k: {
                "n": len(rs),
                **{
                    m: median(r[m] for r in rs)
                    if m == "gap"
                    else mean(r[m] for r in rs)
                    if m in logits
                    else sum(r[m] for r in rs)
                    for m in rs[0]
                },
            }
            for k, rs in stats.items()
        },
    }


def main(n):
    torch.set_num_threads(1)
    vocab = load_vocab()
    data = {"source": digest(Path(__file__)), "policy": lock("sequence50")}
    for hero, rs in read("sequence50").items():
        with ThreadPoolExecutor(n) as pool:
            rows = [r for block in pool.map(trace, rs) for r in block]
        data[hero] = compare(rows, vocab)
        print(hero, len(rows), data[hero]["error"], flush=True)
    Path("results/graph50-menus.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
