"""Find the first sampled draft disagreement under inference-only graph switches."""

from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g27_graph import COEFS
from g65_panel import paired
from g70_panel import distribution
from g82_eval import file, read
from v8_collect import digest


def changes(a, b, mult):
    if (a["hero"], a["opening"], a["stream"]) != (b["hero"], b["opening"], b["stream"]):
        raise ValueError("not paired")
    left = zip(a["picks"], a["context57"], strict=True)
    right = zip(b["picks"], b["context57"], strict=True)
    for i, (x, y) in enumerate(zip_longest(left, right), 1):
        if x is None or y is None:
            return ("mismatch",)
        (act, f, offers, j, t), (at, cards, _, z, edges, on) = x
        (act0, f0, offers0, k, t0), (at0, cards0, _, z0, _, off) = y
        if (
            (act, f, offers, t, at, cards) != (act0, f0, offers0, t0, at0, cards0)
            or t != at
            or not np.allclose(z, z0, atol=1e-5, rtol=0)
        ):
            return ("mismatch",)
        if j == k:
            continue
        take = np.array([c == 17 for c, _ in offers])
        bias = np.asarray(edges) @ COEFS["strong"]
        for scale, logits in ((1, on), (mult, off)):
            p = distribution(np.array(z), bias * scale, take, 0.35)
            actual = np.exp(logits - np.max(logits))
            if not np.allclose(p, actual / actual.sum(), atol=5e-6, rtol=0):
                raise ValueError("could not replay graph")
        if not take[j] or not take[k]:
            return ("other",)
        # Score the larger graph weight minus the smaller one.
        more, less = (j, k) if mult == 0 else (k, j)
        return (
            "change",
            i,
            f,
            int(bias[more] > bias[less] + 1e-6),
            int(z[more] < z[less] - 1e-6),
            offers[more][1],
            offers[less][1],
        )
    return ("same",) if a["trace54"] == b["trace54"] else ("mismatch",)


def summarize(pairs, mult, vocab):
    counts = Counter()
    moves = Counter()
    gaps = []
    for a, b in pairs:
        x = changes(a, b, mult)
        counts[x[0]] += 1
        if x[0] != "change":
            continue
        _, i, f, higher, lower, m, n = x
        counts.update(
            first=int(i == 1),
            early=int(f <= 5),
            higher=higher,
            lower=lower,
            opposed=higher * lower,
        )
        moves[(vocab[n][1], vocab[m][1])] += 1
        gaps.append(
            [(a[t] - b[t]) * (1 if mult == 0 else -1) for t in ("act1", "complete_j")]
        )
    return {
        "counts": counts,
        "common": [[*p, n] for p, n in moves.most_common(5)],
        "conditional": [paired(list(x)) for x in zip(*gaps, strict=True)],
    }


def main():
    vocab = load_vocab()
    actors = ("full", "off", "boost")
    data = {k: read(k) for k in actors}
    result = {
        "code": digest(Path(__file__)),
        "files": {k: digest(file(k)) for k in actors},
        "heroes": {
            h: {
                k: summarize(zip(data["full"][h], data[k][h], strict=True), m, vocab)
                for k, m in (("off", 0), ("boost", 4))
            }
            for h in HEROES
        },
    }
    Path("results/graph82-diverge.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
