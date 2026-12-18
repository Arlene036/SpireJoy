"""Paired greedy A10 starts. Remove all graph internals before terminal payment."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from g5_eval import paired
from g5_evidence import trace
from g6_diagnose import planner, support
from g6_eval import COLS
from g6_evidence import outcome
from g6_panel import ARMS as OLD
from g6_panel import policy
from g6_run import audit as check_old
from g7_controls import CONTROLS, locked
from g7_run import (
    ARMS,
    BIN,
    OUT,
    ROLES,
    ROOT,
    STARTS,
    audit,
    check,
    digest,
    legacy,
    read,
    weights,
    write,
)
from kg_report import (
    GRAPH,
    PACKAGE,
    Joy16RewardModel,
    Pulse,
    context,
    load_vocab,
    observe_run,
    summarize,
)

DEST = Path("results/graph7.json")


def evaluate(key, community, *, panel=None):
    judge = Joy16RewardModel()
    vocab = load_vocab()
    roles = json.loads(GRAPH.read_text())["roles"]
    table, rows = {}, {}
    if panel is None:
        starts, modern = STARTS, key in ARMS
        src = OUT / key
        head = check(key) if key in ARMS else policy(key)
        if (
            key in CONTROLS
            and json.loads((src / "config.json").read_text())
            != locked()["controls"][key]
        ):
            raise ValueError("stale control")
    else:
        src, head, starts = panel
        modern = True
    for h in ROLES:
        pulse = Pulse(h)
        counts = {
            k: Counter()
            for k in ("follow", "support", "witnesses", "changed", "planner", "local")
        }
        data = rows[h] = []
        caps = 0
        for s in starts:
            (g,) = read(src / f"{h}-{s}.gz")
            if modern:
                counts["local"].update(audit(g, head))
                g = legacy(g)
            else:
                check_old(g, head, False)
            caps += int(bool(g.get("cap")))
            links = context(g, vocab, roles)
            for v in links.values():
                v.pop("matched", None)  # logit delta is not a match indicator
            if h == "Silent":
                counts["planner"].update(planner(g))
            counts["support"].update(support(g))
            a, b = outcome(g)
            counts["changed"].update(a)
            counts["witnesses"].update(b)
            t = trace(g)
            counts["follow"].update(t)
            g.pop("kg")
            item = observe_run(g, h, "joy16", judge, pulse, vocab, roles)
            item.update(links=links, witness=t["with_transfer"])
            data.append(item)
        report = table[h] = summarize(data, community[h])
        report.update(**counts, caps=caps)
        print(
            key,
            h,
            report["wins"],
            report["high"],
            counts["follow"]["with_transfer"],
            caps,
            flush=True,
        )
    return table, rows


def compare(rows, heroes):
    result = paired(rows, heroes, STARTS)
    for k in ["bare", "misplaced", "double"]:
        result["active-" + k] = paired(
            {"active": rows["active"], "plain": rows[k]}, heroes, STARTS
        )["active-plain"]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("undefined bootstrap statistics")
    return result


def main():
    if json.loads((OUT / "locked.json").read_text()) != locked():
        raise ValueError("changed plan")
    ref = json.loads(Path("results/graph6.json").read_text())["community"]
    cells, rows, train = {}, {}, {}
    for key, label in {**{k: OLD[k] for k in CONTROLS}, **ARMS}.items():
        info = json.loads((ROOT / label / "summary.json").read_text())
        if info["actors"] != list(map(digest, weights(label))) or info[
            "model"
        ] != digest(PACKAGE):
            raise ValueError("checkpoint mismatch")
        train[label] = info
        if "--follow" in sys.argv:
            for _ in range(450):
                if all(
                    (OUT / key / f"{h}-{s}.gz").is_file() for h in ROLES for s in STARTS
                ):
                    break
                time.sleep(2)
        cells[key], rows[key] = evaluate(key, ref)
    for f in ("collection", "start"):
        for info in train.values():
            if info[f] != train["edgeplain"][f]:
                raise ValueError("unpaired training")
    if (
        train["embed7"]["data"] != train["edgeplain"]["data"]
        or train["noise7"]["data"] != train["embed7"]["data"]
    ):
        raise ValueError("unmatched samples")
    result = {h: compare(rows, [h]) for h in ROLES}
    result["all"] = compare(rows, ROLES)
    write(
        DEST,
        {
            "train": train,
            "community": ref,
            "cells": cells,
            "paired": result,
            "paired_columns": COLS,
            "reward": digest(PACKAGE),
            "sim": digest(BIN),
            "plan": locked(),
            "arms": ARMS,
        },
    )


if __name__ == "__main__":
    main()
