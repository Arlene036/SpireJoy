"""Which graph links were visible when the focal card got zero bonus? Evaluation only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g27_graph import COEFS
from g92_match import project
from g104_context import GRAPH, PANEL
from g111_eval import file, read
from v8_collect import digest

OUT = Path("results/graph111-coverage.json")


def matrix(nodes):
    forward = {}
    backward = {}
    for v in nodes:
        tag = v["id"]
        forward[tag] = {i for g in v.get("groups", []) for i in g["targets"]}
        for i in forward[tag]:
            backward.setdefault(i, set()).add(tag)
    return forward, backward


def basic_gap(groups, cards, options):
    """Hypothetical maximum unmet need over starter sources only."""
    held = Counter(s.removesuffix("_CARD") for s in cards)
    values = Counter()
    for source in held.keys() & groups.keys():
        for collection in groups[source]:
            score = 1 / (1 + sum(held[x] for x in collection))
            for target in collection:
                values[target] = max(values[target], score)
    return np.asarray([values[t] for t in options])


def report():
    links = matrix(json.loads(GRAPH.read_text())["nodes"])
    path = Path("runs/g39/fast/build/examples/solo.json")
    solo = json.loads(path.read_text())["sources"]
    live = matrix(
        [
            {
                "id": k.removesuffix("_CARD"),
                "groups": [
                    {"targets": [t.removesuffix("_CARD") for t in g]} for g in groups
                ],
            }
            for k, groups in solo.items()
        ]
    )
    names = json.loads(PANEL.read_text())["community"]
    lex = load_vocab()
    out = {
        "source": digest(Path(__file__)),
        "records": digest(file("full")),
        "graph": digest(GRAPH),
    }
    out["solo"] = digest(path)
    out["compiler"] = digest(Path("kg_build.py"))
    valid = Counter(i.removesuffix("_CARD") for k, i in lex.values() if k == "card")
    basics = {
        v["id"]: [{j for j in g["targets"] if valid[j] == 1} for g in v["groups"]]
        for v in json.loads(GRAPH.read_text())["nodes"]
        if not v["coop"] and v["rarity"] == "Basic" and valid[v["id"]] == 1
    }
    out["starter"] = {}
    for h, rows in read("full").items():
        stats = Counter()
        counts = {t: Counter() for t in names[h]}
        for r in rows:
            for (_, _, opts, chosen, j), (ix, cards, _, z, x, _) in zip(
                r["picks"], r["context57"], strict=True
            ):
                if ix != j:
                    raise ValueError("unmatched state")
                active = {s.removesuffix("_CARD") for s in cards}
                labels = [
                    lex[i][1].removesuffix("_CARD") if k == 17 else "" for k, i in opts
                ]
                bias = np.asarray(x) @ COEFS["strong"]
                gap = basic_gap(basics, cards, labels)
                take = np.asarray([bool(t) for t in labels])
                probs = {}
                for level, weight in [("default", 0), ("quarter", 0.25), ("unit", 1)]:
                    alt = np.asarray(x, dtype=float).copy()
                    alt[:, 0] = np.maximum(alt[:, 0], weight * gap)
                    p = project(z, alt, take, 1)
                    probs[level] = p
                    if not np.allclose(p[~take], probs["default"][~take]):
                        raise ValueError("modified skip mass")
                    stats[level] += int(p.argmax() != probs["default"].argmax())
                stats["menus"] += 1
                for t in set(labels) & counts.keys():
                    matches = [bool(d.get(t, set()) & active) for d in links]
                    key = (
                        "both"
                        if all(matches)
                        else "needs"
                        if matches[0]
                        else "supplies"
                        if matches[1]
                        else "neither"
                    )
                    own = max(b for b, q in zip(bias, labels, strict=True) if q == t)
                    rivals = [
                        b for b, q in zip(bias, labels, strict=True) if q and q != t
                    ]
                    c = counts[t]
                    mask = np.array([q == t for q in labels])
                    c["n"] += 1
                    for label, prob in probs.items():
                        c[label] += float(prob[mask].sum())
                    hit = any(d.get(t, set()) & active for d in live)
                    c["compiled"] += int(hit)
                    c["only_in_reference"] += int(any(matches) and not hit)
                    c["compiled_zero"] += int(hit and abs(own) < 1e-7)
                    c[key] += 1
                    c[key + "_zero"] += int(abs(own) < 1e-7)
                    c[key + "_picked"] += int(labels[chosen] == t)
                    c[key + "_outscored"] += int(
                        bool(rivals) and max(rivals) > own + 1e-7
                    )
        out["starter"][h] = stats
        out[h] = counts
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
