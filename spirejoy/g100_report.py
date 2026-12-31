"""Audit the origin of both towers before aggregating paired trials."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g97_report as parent
from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g91_report import COMMUNITY, LEXICON, ROOT, describe
from g92_match import measure
from g93_report import conditional_graph, distribution
from g97_nav import OUT
from g98_play import home as prior
from g98_report import extra, lineage, prefix
from g98_stages import PATHS
from g98_train import sources as fixed_sources
from g100_bank import INDEX
from g100_eval import file, read
from g100_play import ARMS, KEYS, NEW, PAIRS, TEST, home, stamp
from g100_train import PER_GROUP, TEACHER, sources
from v8_collect import digest


def verify_training():
    def directory(k):
        return home(k) if k in NEW else prior(k)

    def locked(k):
        return sources(k) if k in NEW else fixed_sources(k)

    with patch.multiple(
        parent, home=directory, TEST=TEST, NEW=("fixed", *NEW), sources=locked
    ):
        training = parent.verify_training()
    weights = {k: identity(v) for k, v in PATHS.items()}
    if (
        weights["start"] != training["practice"]["weights"]["0"]
        or weights["joy64"] != training["practice"]["weights"]["64"]
        or weights["win64"] != training["binary"]["weights"]["64"]
    ):
        raise ValueError("unexpected parent")
    info = lineage(weights)
    info["same_initial_weights"] = info.pop("same_initial_replay")
    menus = json.loads((ROOT / "graph100-probes.json").read_text())
    if menus["index"] != digest(INDEX) or menus["source"] != digest(
        Path("g100_probes.py")
    ):
        raise ValueError("inconsistent sample")
    expected = [
        sum(menus["menus"][h][str(t)]["train"][str(a)]["usable"] for h in HEROES)
        for a in (1, 2)
        for t in (1, 10)
    ]
    for k in NEW:
        copies = Counter()
        losses = []
        pairs = 0
        for line in (home(k) / "train.jsonl").read_text().splitlines():
            b = json.loads(line)
            t = b["transfer"]
            m = b["menus100"]
            copies.update(t["copies"])
            if (
                t["target_temperature"] != TEACHER
                or m["available"] != expected
                or m["count"] != 4 * PER_GROUP
                or len(m["loss"]) != b["steps"]
                or not np.isfinite(m["loss"]).all()
            ):
                raise ValueError("incorrect auxiliary batch")
            pairs += m["ordered"]
            losses.extend(m["loss"])
        if not copies["duplicate"] or copies["mismatch"]:
            raise ValueError("bad public counts")
        training[k].update(
            copies=copies,
            teacher_temperature=TEACHER,
            aux_steps=len(losses),
            ordered_with_repeats=pairs,
            menu_rank=float(np.mean(losses)) if losses else None,
        )
    return training, info


def save(tag, value):
    p = ROOT / ("graph100" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def stages(rows):
    by_act = {}
    for a in (1, 2, 3):
        menus = [p for r in rows for p in r["picks"] if p[0] == a]
        by_act[a] = [sum(p[2][p[3]][0] == 18 for p in menus), len(menus)]
    return by_act


def study():
    train, origin = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph100-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g100_audit.py")):
        raise ValueError("invalid audit")
    results = {k: read(k) for k in ARMS}
    files = {k: digest(file(k)) for k in ARMS}
    save(
        "usage",
        {
            k: {"records": files[k], "heroes": {h: use(rs) for h, rs in by.items()}}
            for k, by in results.items()
        },
    )
    panel = json.loads(COMMUNITY.read_text())["community"]
    lex = json.loads(LEXICON.read_text())
    vocab = load_vocab()
    picks = {
        "source": files["full"],
        "community": digest(COMMUNITY),
        "files": files,
        "lexicon": digest(LEXICON),
    }
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {
            s: digest(Path(s))
            for s in (
                "g97_report.py",
                "g98_report.py",
                "g94_report.py",
                "g92_signal.py",
                "g92_match.py",
                "g93_report.py",
            )
        },
        "training": train,
        "lineage": origin,
        "navigation": digest(OUT),
        "probes": digest(ROOT / "graph100-probes.json"),
        "locks": locks,
        "files": files,
        "audit": digest(audit),
    }
    for h in HEROES:
        blocks = {k: rs[h] for k, rs in results.items()}
        names = list(panel[h])
        fields = names + ["skip"]
        picks[h] = {
            "fields": fields,
            "by_act": {k: stages(v) for k, v in blocks.items()},
            "prefix": {
                a + "-" + b: prefix(blocks[a], blocks[b])
                for a, b in [
                    ("full", "off"),
                    ("boost", "full"),
                ]
            },
            "support": conditional_graph(blocks["full"], names, vocab, lex),
            "fixed_full": measure(blocks["full"], names, vocab),
            "counts": {
                k: counts(rs, names, vocab).sum(0).astype(int).tolist()
                for k, rs in blocks.items()
            },
            "graph": {k: coverage(blocks[k], lex) for k in KEYS},
            "common_size": {
                a + "-" + b: common_size(blocks[a], blocks[b]) for a, b in PAIRS
            },
        }
        stats = {k: [extra(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
            "reward": {k: distribution(rs) for k, rs in blocks.items()},
            "cells": {k: describe(rs, stats[k]) for k, rs in blocks.items()},
            "comparisons": {
                a + "-" + b: {
                    t: paired(
                        [x[t] - y[t] for x, y in zip(stats[a], stats[b], strict=True)]
                    )
                    for t in stats[a][0]
                }
                for a, b in PAIRS
            },
        }
    summary["picks"] = save("choices", picks)
    save("", summary)
    print("Verified", len(ARMS) * len(HEROES) * len(TEST), "starts")


if __name__ == "__main__":
    study()
