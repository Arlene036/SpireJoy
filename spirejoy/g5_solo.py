"""Sensitivity of reverse coverage to unreachable co-op groups in solo episodes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g5_run import EVAL, GRAPH, ROLES, TRAIN, check, inputs, offsets, read, write
from kg_rank import rank


def prune(graph):
    # Restrict only the three targets absent from solo context and offer lists.
    coop = {v["id"] for v in json.loads(GRAPH.read_text())["nodes"] if v["coop"]}
    clean = {
        s: [[v for v in q if v.removesuffix("_CARD") not in coop] for q in groups]
        for s, groups in graph["sources"].items()
    }
    return {**graph, "sources": clean}


def main():
    graph = prune(inputs())
    result = {
        "unreachable_groups": sum(
            int(bool(a) and not b)
            for s, gs in graph["sources"].items()
            for a, b in zip(inputs()["sources"][s], gs, strict=True)
        )
    }
    for training in (True, False):
        src = check("parent" if training else "both5", "both", training)
        row = result["train" if training else "eval"] = {}
        for h in ROLES:
            m = row[h] = Counter()
            for s in TRAIN if training else EVAL:
                (g,) = read(src / f"{h}-{s}.gz")
                for (act, _, offers, _, _), (_, deck, d, z) in zip(
                    g["picks"], g["kg"], strict=True
                ):
                    if len(offers) <= 1:
                        continue
                    d = np.array(d, dtype=np.float32)
                    z = np.array(z, dtype=np.float32)
                    refined = offsets(deck, offers, graph, act, "both")
                    a = rank(z, d, offers, training)
                    b = rank(z, refined, offers, training)
                    m.update(
                        menus=1,
                        biased=int(abs(refined - d).max() > 1e-5),
                        changed_top=int(a.argmax() != b.argmax()),
                    )
    write(Path("results/graph5-solo.json"), result)
    print(result)


if __name__ == "__main__":
    main()
