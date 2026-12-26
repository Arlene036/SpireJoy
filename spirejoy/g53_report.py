"""Summarize matched runs. Never treat missing wins as zero conditional highlights."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS, graph_effect
from g46_report import stages
from g51_report import ppo
from g53_eval import file, read
from g53_play import ARMS, BASE, stamp
from g53_screen import TEST
from v8_collect import digest

MATCHES = [("edge", "off"), ("gain", "off")]
CONTRASTS = [
    *MATCHES,
    ("strict", "win"),
    ("strict", "pre"),
    ("parent", "strict"),
    ("terminal", "parent"),
    ("progress", "parent"),
    ("progress", "terminal"),
    ("edge", "plain"),
    ("edge", "progress"),
    ("plain", "progress"),
    ("search", "parent"),
    ("map", "search"),
    ("all", "search"),
    ("learned", "search"),
    ("pilot", "learned"),
    ("pilot", "edge"),
    ("team", "pilot"),
    ("team", "all"),
]


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(147300000 <= s < 148000000 for s in TEST)
    ):
        raise ValueError("wrong split")
    vocab = load_vocab()
    summary = {}
    data = {}
    for k in ARMS:
        by = read(k)
        data[k] = by
        for rs in by.values():
            if len(rs) != 1000 or [r["opening"] for r in rs] != TEST:
                raise ValueError("incomplete panel")
        summary[k] = {h: cell(rs, vocab) for h, rs in by.items()}
        print(
            k,
            [(t["wins"], t["act1"], t["act2"], t["skip"]) for t in summary[k].values()],
            flush=True,
        )
    training = {
        k: json.loads((BASE / k / "training.json").read_text())
        for k in ("terminal", "progress", "edge", "plain")
    }
    common = []
    for key, bank, tag, script in [
        ("edge", BASE.parent / "g52/internal", "no_offset", "g52_ablate.py"),
        ("plain", BASE / "without", "no_graph", "g53_plain.py"),
    ]:
        init = json.loads((bank / "training.json").read_text())
        src = init["source"].copy()
        if (
            src.pop(tag) != digest(Path(script))
            or init["tensor"] != digest(bank / "scratch.pt")
            or training[key]["source"]["init"] != init["tensor"]
            or training[key]["history"][0]["start"] != init["weights"]
        ):
            raise ValueError("unmatched initialization")
        common.append(src)
        log = training[key]["history"]
        if (
            [x["step"] for x in log] != list(range(1, 65))
            or max(x["maxerr"] for x in log) > 5e-4
            or any(bool(x["link_norm"]) != (key == "edge") for x in log)
        ):
            raise ValueError("inconsistent training")
    if (
        common[0] != common[1]
        or training["terminal"]["data"] != training["progress"]["data"]
    ):
        raise ValueError("map data mismatch")
    report = {
        "cells": summary,
        "common": common[0],
        "stages": {
            k: {h: stages(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
                    "resource": sum((Counter(r["resource48"]) for r in rs), Counter()),
                    "discard_windows": sum(
                        (Counter(r["choices44"]) for r in rs), Counter()
                    ),
                }
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in CONTRASTS
        },
        "flips": {
            a + "-" + b: {h: graph_effect(data[a][h], data[b][h]) for h in HEROES}
            for a, b in MATCHES
        },
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": digest(Path("results/graph53-panel.json")),
        "training": training,
        "fresh": ppo(),
    }
    Path("results/graph53.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
