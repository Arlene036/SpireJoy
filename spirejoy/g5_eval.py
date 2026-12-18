"""Matched branch comparisons. No feedback to training or checkpoint selection."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import kg_run
from g5_build import BIN
from g5_evidence import trace
from g5_run import (
    EVAL,
    NAMES,
    OUT,
    ROLES,
    TRAIN,
    audit,
    check,
    digest,
    folder,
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

CELLS = {
    "w": ("edgewin", "off"),
    "plain": ("edgeplain", "off"),
    "both": ("both5", "both"),
    "internal": ("both5", "off"),
    "inference": ("edgeplain", "both"),
    "forward": ("dir5", "forward"),
    "forward_off": ("dir5", "off"),
    "rotate_off": ("rot5", "off"),
    "rotate": ("rot5", "rotate"),
}
DEST = Path("results/graph5.json")


def paired(rows, h, seeds=EVAL):
    half = len(seeds) // 2
    rng = np.random.default_rng(11842)
    ix = np.column_stack(
        [rng.integers(i, i + half, size=(5000, half)) for i in (0, half)]
    )
    stats = {}
    for name, cell in rows.items():
        data = sum(
            np.array(
                [[x["wins"], x["high"], x["reward"], x["witness"]] for x in cell[hero]]
            )
            for hero in h
        )
        w, j, r, t = np.vstack([data.sum(0), data[ix].sum(1)]).T
        n = len(seeds) * len(h)
        stats[name] = np.stack([w / n, j / w, j / n, r / n, t / n], axis=1)
    out = {}
    for a, value in stats.items():
        for b in (
            "w",
            "plain",
            "internal",
            "rotate",
            "rotate_off",
            "inference",
            "forward",
        ):
            if a == b or b not in stats:
                continue
            d = value - stats[b]
            out[a + "-" + b] = np.column_stack(
                [d[0], *np.quantile(d[1:], [0.025, 0.975], axis=0)]
            ).tolist()
    return out


def evaluate(label, mode, src, baseline, community, seeds=EVAL):
    judge = Joy16RewardModel()
    groups = json.loads(GRAPH.read_text())["roles"]
    v = load_vocab()
    table = {}
    rows = {}
    for h in ROLES:
        p = Pulse(h)
        data = rows[h] = []
        together = Counter()
        caps = []
        for s in seeds:
            path = src / f"{h}-{s}.gz"
            (g,) = read(path)
            if baseline:
                kg_run.inspect(g, 0, False)
            else:
                audit(g, mode, False)
            if g.get("cap"):
                caps.append([s, g["floor"], g["cap"]])
            tracks = trace(g)
            together.update(tracks)
            links = context(g, v, groups)
            g.pop("kg")
            row = observe_run(g, h, "joy16", judge, p, v, groups)
            row["links"] = links
            row["witness"] = tracks["with_transfer"]
            data.append(row)
        report = table[h] = summarize(data, community[h])
        report.update(follow=together, caps=caps)
        if baseline:
            ref = json.loads(Path("results/graph4.json").read_text())["cells"][
                label + "0"
            ][h]
            if any(
                report[k] != ref[k] for k in ("runs", "wins", "high", "picks", "skip")
            ):
                raise ValueError("control changed")
        print(
            label,
            mode,
            h,
            report["wins"],
            report["high"],
            together["with_transfer"],
            round(report["avg"]["P"], 3),
            flush=True,
        )
    return table, rows


def main(wait):
    if set(EVAL) & set(TRAIN):
        raise ValueError("seed overlap")
    base = json.loads(Path("results/graph4.json").read_text())
    train = {}
    for name in NAMES.values():
        meta = json.loads((kg_run.ROOT / name / "summary.json").read_text())
        if (
            meta["start"] != base["train"]["edgeplain"]["start"]
            or meta["model"] != digest(PACKAGE)
            or meta["collection"] != base["train"]["edgeplain"]["collection"]
            or meta["inputs"] != check_config(name)
            or meta["actors"] != list(map(digest, weights(name)))
            or any(digest(Path(k)) != v for k, v in meta["source"].items())
        ):
            raise ValueError("training provenance changed")
        train[name] = meta
    report = {
        "community": base["community"],
        "train": train,
        "scorer": digest(PACKAGE),
        "sim": digest(BIN),
        "graph": digest(GRAPH),
        "cells": {},
        "policies": CELLS,
        "actors": {l: list(map(digest, weights(l))) for l, _ in CELLS.values()},
    }
    rows = {}
    for name, (label, mode) in CELLS.items():
        baseline = name in ("plain", "w")
        if baseline:
            src = kg_run.check(label, 0, False)
        else:
            while (
                wait
                and len(list(folder(label, mode, False).glob("*.gz"))) < len(EVAL) * 2
            ):
                time.sleep(4)
            src = check(label, mode, False)
        result, rows[name] = evaluate(label, mode, src, baseline, report["community"])
        report["cells"][name] = result
        write(OUT / f"{name}.json", result)
    report["paired"] = {h: paired(rows, [h]) for h in ROLES}
    report["paired"]["all"] = paired(rows, ROLES)
    report["paired_columns"] = [
        "wins_per_start",
        "high_per_win",
        "high_per_start",
        "mean_return",
        "win_with_transfer_per_start",
    ]
    write(DEST, report)


def check_config(label):
    from g5_run import config

    return config("parent", next(k for k, v in NAMES.items() if v == label), True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--monitor", action="store_true")
    main(cli.parse_args().monitor)
