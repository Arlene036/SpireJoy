"""Paired A10 outcomes and deployment digests. All metrics are post-training."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g4_collect import ROOT as OUT
from g4_collect import signature
from g4_distill import MORE
from g4_fit import ARMS
from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel
from kg_build import BIN, CHECKED
from kg_rank import RANKED, RULE
from kg_report import observe_run, summarize
from kg_run import (
    EVAL,
    GRAPH,
    ROLES,
    ROOT,
    TRAIN,
    check,
    digest,
    read,
    run,
    weights,
    write,
)
from pulse_reward import Pulse

LABELS = (*ARMS, *(l for l, _, _ in MORE), "edgecontext", "edgereverse")
CELLS = tuple((l, 0, False) for l in LABELS) + (("edgelink", 3, False),)
REPORT = Path("results/graph4.json")


def paired(rows, heroes):
    # Resample openings in pairs, retaining both roles and stratifying by panel.
    rng = np.random.default_rng(11842)
    half = len(EVAL) // 2
    ids = np.column_stack(
        [rng.integers(i, i + half, size=(5000, half)) for i in (0, half)]
    )
    tables = {}
    for name in rows:
        a = sum(
            np.array([[r["wins"], r["high"]] for r in rows[name][h]]) for h in heroes
        )
        w, j = np.vstack([a.sum(0), a[ids].sum(1)]).T
        tables[name] = np.stack(
            [w / (len(heroes) * len(EVAL)), j / w, j / (len(heroes) * len(EVAL))],
            axis=1,
        )
    out = {}
    for a, b in [
        ("edgeplain0", "edgewin0"),
        ("edgelink0", "edgeplain0"),
        ("edgelink0", "edgefake0"),
        ("edgelink3", "edgelink0"),
        ("edge60", "edge30"),
        ("edge60", "edgeperm0"),
        ("edgecontext0", "edgereverse0"),
        ("edgecontext0", "edge60"),
        *[
            (l, b)
            for l in ("edgelink0", "edgelink3", "edge30", "edge60", "edgecontext0")
            for b in ("edgewin0", "edgeplain0", "edgelink0")
            if l != b
        ],
    ]:
        if a in tables and b in tables:
            x = tables[a] - tables[b]
            out[f"{a}-{b}"] = np.column_stack(
                [x[0], *np.quantile(x[1:], [0.025, 0.975], axis=0)]
            ).tolist()
    return out


def cell(lam, label, community):
    src = check(label, lam, False)
    groups = json.loads(GRAPH.read_text())["roles"]
    vocab = load_vocab()
    judge = Joy16RewardModel()
    tables = {}
    rows = {}
    for role in ROLES:
        data = rows[role] = []
        pulse = Pulse(role)
        for s in EVAL:
            path = src / f"{role}-{s}.gz"
            audit = path.with_suffix(".observer.json")
            if audit.exists() and json.loads(audit.read_text())["sim"] != digest(
                CHECKED
            ):
                raise ValueError("unverified observer")
            (g,) = read(path)
            data.append(
                observe_run(g, role, label + str(lam), judge, pulse, vocab, groups)
            )
        r = tables[role] = summarize(data, community[role])
        print(
            label, lam, role, r["wins"], r["high"], round(r["avg"]["P"], 3), flush=True
        )
    return tables, rows


def ready(wait):
    import time

    pending = list(CELLS)
    while pending:
        for c in pending.copy():
            label, scale, _ = c
            if wait and len(list((ROOT / f"eval-{label}-{scale}").glob("*.gz"))) < len(
                EVAL
            ) * len(ROLES):
                continue
            pending.remove(c)
            yield c
        if pending:
            time.sleep(5)


def report(partial=False, wait=False):
    if set(TRAIN) & set(EVAL):
        raise ValueError("overlap")
    prev = json.loads(Path("results/graph3.json").read_text())
    community = prev["community"]
    report = {
        "community": community,
        "cells": {},
        "train": {},
        "scorer": digest(PACKAGE),
        "observer": digest(CHECKED),
        "ranked": digest(RANKED),
        "normalizer": digest(RULE),
    }
    tables = {}
    for label, scale, _ in ready(wait):
        name = label + str(scale)
        if (
            partial
            and len(list((ROOT / f"eval-{label}-{scale}").glob("*.gz"))) < len(EVAL) * 2
        ):
            continue
        info = json.loads((ROOT / label / "summary.json").read_text())
        if (
            info["actors"] != list(map(digest, weights(label)))
            or info["model"] != digest(PACKAGE)
            or info["graph"] != digest(GRAPH)
            or info["collection"] != signature()
            or info["inputs"]["sim"] != digest(BIN)
            or info["source"] != [digest(Path(f)) for f in ["g4_fit.py", "g4_data.py"]]
        ):
            raise ValueError("provenance")
        if "transfer" in info and (
            info["transfer"]["source"] != digest(Path("g4_distill.py"))
            or info["parent"] != list(map(digest, weights("edgelink")))
        ):
            raise ValueError("distillation mismatch")
        if "contrast" in info and (
            info["contrast"]["source"] != digest(Path("g4_context.py"))
            or info["parent"] != list(map(digest, weights("edgelink")))
        ):
            raise ValueError("contrast mismatch")
        report["train"][label] = info
        report["cells"][name], tables[name] = cell(scale, label, community)
    if partial:
        return
    report["paired"] = {role: paired(tables, [role]) for role in ROLES}
    report["paired"]["all"] = paired(tables, ROLES)
    report["probe"] = json.loads((OUT / "final.json").read_text())
    if set(report["probe"]["arms"]) != set(LABELS) | {"parent"}:
        raise ValueError("missing controls")
    write(REPORT, report)


def simulate(jobs):
    from g4_guard import build, check_cap
    from kg_build import BIN

    build()
    while True:
        try:
            run(list(CELLS), jobs)
            return
        except subprocess.CalledProcessError as exc:
            # Only a confirmed cap from the same actor, role and start can bypass
            # the older observer's won/lost assertion. Other errors remain fatal.
            cmd = exc.cmd
            if (
                cmd[0] != BIN
                or cmd[5] != "trace-eval"
                or b"panicked" not in (exc.stderr or b"")
            ):
                raise
            check_cap(cmd[1].parent.name, cmd[3], int(cmd[4]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--simulate", action="store_true")
    cli.add_argument("--jobs", type=int, default=11)
    cli.add_argument("--monitor", action="store_true")
    args = cli.parse_args()
    if args.simulate:
        simulate(args.jobs)
    report(args.partial, args.monitor)
