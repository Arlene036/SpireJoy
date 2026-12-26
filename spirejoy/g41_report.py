"""Validate provenance, summarize both heroes and estimate matched differences."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_report import cell
from g40_eval import METRICS
from g40_restart import NEW, validate
from g41_eval import OPENINGS, OUT, POLICIES, lock, read
from v8_collect import digest


def save(suffix, record):
    Path(f"results/graph41{suffix}.json").write_text(encode(record) + "\n")


def training(arm):
    from g41_train import RANGES, hashes, strength

    root = OUT / arm
    start, end = RANGES[arm]
    parent = NEW["joy40"] if not start else OUT / "shared/step64"
    adam = OUT / ("replay" if not start else "shared") / "base.pt"
    protocol = {
        "arm": arm,
        "source": hashes(),
        "parent": identity(parent),
        "adam": digest(adam),
    }
    if json.loads((root / "protocol.json").read_text()) != protocol:
        raise ValueError("training protocol changed")
    rows = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(rows) != end - start or json.loads((root / "complete.json").read_text()) != {
        "adam": digest(root / "base.pt"),
        "model": identity(root / f"step{end}"),
    }:
        raise ValueError("missing update or checkpoint")
    for i, r in enumerate(rows, start):
        if (
            r["step"] != i + 1
            or r["alpha"] != strength(arm, i + 1)
            or r["maxerr"] > 5e-4
            or r["policy"]["edges"] != identity(parent)["edges"]
            or (
                i % 16 == 0
                and r["policy"] != identity(parent if i == start else root / f"step{i}")
            )
            or any(c["cap"] for c in r["cells"].values())
            or (not r["alpha"] and ("combat" in r or "practice" in r))
        ):
            raise ValueError("unverified training trajectory")
    stats = []
    for offset in range(0, len(rows), 32):
        part = rows[offset : offset + 32]
        stats.append(
            {
                "last": part[-1]["step"],
                "strength": [part[0]["alpha"], part[-1]["alpha"]],
                "maxerr": max(r["maxerr"] for r in part),
                "outcomes": {
                    h: {
                        k: sum(r["cells"][h][k] for r in part)
                        for k in part[0]["cells"][h]
                    }
                    for h in HEROES
                },
                **{
                    k: sum(r[k] for r in part)
                    for k in (
                        "changed",
                        "informative",
                        "winning_options",
                        "steps",
                        "sweeps",
                        "options",
                        "distinct",
                    )
                },
                **{
                    k: sum((Counter(r.get(k, {})) for r in part), Counter())
                    for k in ("combat", "practice")
                },
            }
        )
    return {"protocol": protocol, "groups": stats}


def summary():
    from g40_fresh import START, STEPS
    from g41_resume import make, require

    net, _ = make()
    for arm in ("fresh", "victory"):
        validate(arm)
        require(net, NEW["joy40"].parents[1] / arm / "step0")
    if len(set(OPENINGS)) != 2000 or set(OPENINGS) & set(
        range(START, START + 8 * STEPS)
    ):
        raise ValueError("overlap")
    training_log = {a: training(a) for a in ("shared", "fade", "hold")}
    inputs = {k: lock(k) for k in POLICIES}
    raw = {k: read(k) for k in POLICIES}
    vocab = load_vocab()
    cells = {k: {h: cell(d[h], vocab) for h in HEROES} for k, d in raw.items()}
    comparisons = {}
    for a, b in (
        ("strict41", "victory41"),
        ("strict41", "joy41"),
        ("fade41", "strict41"),
        ("hold41", "strict41"),
        ("hold41", "fade41"),
        ("fade41", "shared41"),
        ("hold41", "shared41"),
    ):
        comparisons[a + "-" + b] = {
            h: contrast(raw[a][h], raw[b][h], METRICS) for h in HEROES
        }
    save(
        "",
        {"train": training_log, "locks": inputs, "cells": cells, "paired": comparisons},
    )


if __name__ == "__main__":
    summary()
