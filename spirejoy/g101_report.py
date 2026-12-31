"""Audit the origin of both towers before aggregating paired trials."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g97_report as parent
from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g83_policy import DRAFT, RESTORED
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
from g100_init import ROOT as CONTROL
from g100_stage import verify as check_warm
from g101_eval import file, read
from g101_play import ARMS, KEYS, NEW, PAIRS, TEST, home, stamp
from g101_train import sources
from v8_collect import digest


def exposure(rows):
    """How often could adding W change a within-menu ranking? Do not count forks as runs."""
    out = {}
    for b in rows:
        audit = b.get("all_forks", b["forks"])
        counters = {}
        for label, values in audit.items():
            h, kind = label.split("/")
            suffix = kind if kind in RESTORED else "fresh"
            stats = out.setdefault(h, {}).setdefault(suffix, Counter())
            stats.update(values)
            if kind in DRAFT:
                counters[label] = Counter(
                    menus=values["menus"], changed=values["win_diff"]
                )
        for item in b["outcomes"]:
            key = item["hero"] + "/" + item["phase"]
            y = np.asarray(item["values"]).reshape(4, item["options"], 6)
            w, j = y[:, :, :2].mean(0).T
            stats = out[item["hero"]][
                item["phase"] if item["phase"] in RESTORED else "fresh"
            ]
            counters[key].subtract(menus=1, changed=int(np.ptp(w) > 0))
            change = not ((j >= j.max() - 1e-7) & (w + j >= (w + j).max() - 1e-7)).any()
            stats.update(
                draft_roots=1,
                joy_separates=int(np.ptp(j) > 1e-7),
                winner_changes=int(change),
            )
        if any(any(c.values()) for c in counters.values()):
            raise ValueError("incomplete draft exposure")
    return out


def held_stream(records):
    """On fresh-start draft forks, select with three continuations and score on the fourth."""
    effects = defaultdict(lambda: defaultdict(list))
    for b in records:
        for item in b["outcomes"]:
            if item["phase"] != "draft":
                continue
            n = item["options"]
            y = np.asarray(item["values"]).reshape(4, n, 6)
            for tag, col in (
                ("terminal", y[:, :, 0] + y[:, :, 1]),
                ("local", y[:, :, 5]),
                ("acts", y[:, :, 2]),
            ):
                for omit, row in enumerate(y):
                    score = np.delete(col, omit, axis=0).mean(0)
                    selected = score >= score.max() - 1e-7
                    diff = row[selected].mean(0) - row.mean(0)
                    effects[tag][(item["hero"], item["opening"])].append(diff)
    result = {}
    for tag, by in effects.items():
        mat = np.stack([np.mean(v, axis=0) for v in by.values()])
        result[tag] = {
            "unique": len(mat),
            **{
                k: paired(mat[:, i])
                for i, k in [(0, "won"), (1, "joy"), (2, "acts"), (5, "local")]
            },
        }
    return result


def verify_training():
    def directory(k):
        return home(k) if k in NEW else prior(k)

    def locked(k):
        return sources(k) if k in NEW else fixed_sources(k)

    with patch.multiple(
        parent, home=directory, TEST=TEST, NEW=("fixed", *NEW), sources=locked
    ):
        training = parent.verify_training()
    training["warm_control"] = check_warm()
    weights = {k: identity(v) for k, v in PATHS.items()}
    if (
        weights["start"] != training["practice"]["weights"]["0"]
        or weights["joy64"] != training["practice"]["weights"]["64"]
        or weights["win64"] != training["binary"]["weights"]["64"]
    ):
        raise ValueError("unexpected parent")
    info = lineage(weights)
    info["same_initial_weights"] = info.pop("same_initial_replay")
    for k in NEW:
        copies = Counter()
        for line in (home(k) / "train.jsonl").read_text().splitlines():
            copies.update(json.loads(line)["transfer"]["copies"])
        if not copies["duplicate"] or copies["mismatch"]:
            raise ValueError("bad public counts")
        training[k]["copies"] = copies
    for name in ("binary", "warm_control", "practice", "fixed", "full"):
        root = CONTROL if name == "warm_control" else directory(name)
        rows = list(map(json.loads, (root / "train.jsonl").read_text().splitlines()))
        stage = rows[64:] if len(rows) == 128 else rows
        training[name]["exposure"] = exposure(stage)
        training[name]["held_stream"] = held_stream(stage)
    return training, info


def save(tag, value):
    p = ROOT / ("graph101" + ("-" + tag if tag else "") + ".json")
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
    audit = ROOT / "graph101-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g101_audit.py")):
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
