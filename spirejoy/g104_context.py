"""Measure existing and later graph support without feeding any card names into training."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g92_match import project
from g104_eval import file, read
from g104_play import CELLS
from v8_collect import digest

GRAPH = Path("knowledge/graph.json")
PANEL = Path("results/graph15.json")


def measures(games, focus, targets, words):
    bins = {str(i): Counter() for i in range(3)}
    follow = Counter()
    for g in games:
        picked = False
        for (_, _, o, c, j), (at, d, _, z, x, _) in zip(
            g["picks"], g["context57"], strict=True
        ):
            if j != at:
                raise ValueError("unmatched offer")
            take = np.array([k == 17 for k, _ in o])
            options = [words[i] if k == 17 else "" for k, i in o]
            if picked:
                follow["later_offers"] += 1
                if targets.intersection(options):
                    follow["with_target"] += 1
                    follow["added_target"] += int(options[c] in targets)
                continue
            if focus not in options:
                continue
            support = sum(v.removesuffix("_CARD") in targets for v in d)
            counter = bins[str(min(2, support))]
            no, on = (project(z, x, take, level) for level in (0, 1))
            if not np.allclose(no[~take], on[~take]):
                raise ValueError("gate changed")
            idx = np.asarray(options) == focus
            top = bool(idx[on.argmax()])
            changed = bool(top and not idx[no.argmax()])
            picked = options[c] == focus
            counter.update(
                offers=1,
                mass_off=float(no[idx].sum()),
                mass_on=float(on[idx].sum()),
                selected=int(picked),
                new_top=int(changed),
                selected_after_flip=int(picked and changed),
            )
            if picked:
                usage = g["usage"][focus]
                counter.update(
                    drawn=int("draw" in usage),
                    played=int("play" in usage),
                    again=int("repeat" in usage),
                )
    return {"before": bins, "after": follow}


def main():
    words = {
        i: name(v).removesuffix("_CARD")
        for i, (kind, v) in vocab().items()
        if kind == "card"
    }
    nodes = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            str(p): digest(p) for p in (PANEL, GRAPH, Path("g92_match.py"))
        },
        "files": {k: digest(file(k)) for k in CELLS},
        "groups": {},
    }
    blocks = {k: read(k) for k in CELLS}
    for h, labels in json.loads(PANEL.read_text())["community"].items():
        for focus in labels:
            for i, group in enumerate(nodes.get(focus, {}).get("groups", [])):
                targets = set(group["targets"])
                out["groups"][f"{focus}/{i}"] = {
                    "need": group["need"],
                    "targets": sorted(targets),
                    "actors": {
                        k: measures(blocks[k][h], focus, targets, words) for k in CELLS
                    },
                }
    Path("results/graph104-context.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
