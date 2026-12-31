"""Stratify the timing audit by observed graph support before the first pickup."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import encode
from g29_usage import name, vocab
from g65_panel import paired
from g112_opportunities import GRAPH, QUESTIONS, support
from g116_activation import FIELDS, RESULT
from g116_play import CELLS, file, read
from v8_collect import digest

OUT = Path("results/graph116-context.json")


def aggregate(items):
    # The same opening can appear under several arms. Weight the opening once.
    grouped = defaultdict(list)
    for r in items:
        if r["status"] == "ok":
            grouped[r["opening"]].append(np.subtract(*r["expectation"]))
    out = {
        "appearances": len(items),
        "valid": sum(map(len, grouped.values())),
        "openings": len(grouped),
    }
    if grouped:
        v = np.stack([np.mean(x, axis=0) for x in grouped.values()])
        out["delta"] = {t: paired(v[:, i]) for i, t in enumerate(FIELDS)}
    return out


def report():
    src = json.loads(RESULT.read_text())
    groups = {
        n["id"]: set(n["groups"][0]["targets"])
        for n in json.loads(GRAPH.read_text())["nodes"]
        if n["id"] in QUESTIONS
    }
    keys = {
        i: name(v)
        for i, (kind, v) in vocab().items()
        if kind == "card" and name(v) in QUESTIONS
    }
    records = {t: {"0-1": [], "2+": []} for t in QUESTIONS}
    for k in CELLS:
        a = src["actors"][k]
        if a["data"] != digest(file(k)):
            raise ValueError("unmatched timing and pickup records")
        starts = {r["opening"]: support(r, keys, groups) for r in read(k)["Silent"]}
        for r in a["rows"]:
            t = r["card"]
            before = starts[r["opening"]][t]
            records[t]["2+" if before >= 2 else "0-1"].append(r)
    return {
        "script": digest(Path(__file__)),
        "data": digest(RESULT),
        "graph": digest(GRAPH),
        "cards": {
            t: {
                "providers": sorted(groups[t]),
                "groups": {k: aggregate(items) for k, items in v.items()},
            }
            for t, v in records.items()
        },
    }


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
