"""Decompose graph effects at fixed natural draft states, after training only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g27_graph import COEFS
from g92_match import project
from g110_eval import file, read
from v8_collect import digest

SOURCE = Path("results/graph15.json")
RESULT = Path("results/graph110-graph.json")


def decomposition(logits, edge, take, focus):
    """Average both insertion orders of the focal rows and the remaining card rows."""
    take = np.asarray(take, bool)
    focus = np.asarray(focus, bool)
    if not focus.any() or np.any(focus & ~take):
        raise ValueError("invalid action")
    edge = np.asarray(edge)
    levels = []
    for on in (np.zeros_like(focus), focus, take & ~focus, take):
        p = project(logits, np.where(on[:, None], edge, 0.0), take, 1)
        levels.append(float(p[focus].sum()))
    off, own, other, both = levels
    own_change = ((own - off) + (both - other)) * 0.5
    rest_change = ((other - off) + (both - own)) * 0.5
    if abs(own_change + rest_change - (both - off)) > 1e-8:
        raise ValueError("incorrect attribution")
    g = edge @ COEFS["strong"]
    return Counter(
        menus=1,
        without=off,
        with_all=both,
        own=own_change,
        other=rest_change,
        zero=int(np.max(np.abs(g[focus])) < 1e-7),
        higher_rival=int(np.any(g[take & ~focus] > g[focus].max() + 1e-7)),
        lower=int(both < off - 1e-7),
        higher=int(both > off + 1e-7),
    )


def report():
    data = read("full")
    names = load_vocab()
    out = {
        "files": {
            str(p): digest(p)
            for p in [
                Path(__file__).relative_to(Path.cwd()),
                SOURCE,
                Path("g27_graph.py"),
                Path("g92_match.py"),
                file("full"),
            ]
        },
        "heroes": {},
    }
    for h, keys in json.loads(SOURCE.read_text())["community"].items():
        sums = {t: Counter() for t in keys}
        for r in data[h]:
            for (_, _, options, _, at), (idx, _, _, z, x, _) in zip(
                r["picks"], r["context57"], strict=True
            ):
                if at != idx:
                    raise ValueError("wrong menu")
                take = [a == 17 for a, _ in options]
                cards = np.array(
                    [
                        names[i][1].removesuffix("_CARD") if a == 17 else ""
                        for a, i in options
                    ]
                )
                for t in set(cards) & set(keys):
                    sums[t].update(decomposition(z, x, take, cards == t))
        out["heroes"][h] = sums
    return out


if __name__ == "__main__":
    result = report()
    RESULT.write_text(encode(result) + "\n")
    for h, groups in result["heroes"].items():
        for t, z in groups.items():
            print(
                h,
                t,
                z["menus"],
                z["zero"],
                z["higher_rival"],
                z["lower"],
                *[
                    round(100 * z[k] / max(1, z["menus"]), 2)
                    for k in ("without", "own", "other", "with_all")
                ],
            )
