"""Join authenticated training histories, action-level checks and independent games."""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np

import g90_report
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g87_schedule import curriculum
from g88_bank import load
from g90_credit import analyze
from g91_eval import file, read
from g91_play import ARMS, KEYS, NEW, PAIRS, PRE, STEPS, TEST, home, stamp
from g91_train import sources
from v8_collect import digest

ROOT = Path("results")
COMMUNITY = ROOT / "graph15.json"
LEXICON = Path("runs/g39/fast/build/examples/solo.json")


def history(k):
    return list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))


def training(k):
    if k in NEW:
        # Read-only binding to G90's established validator for the unchanged runner,
        # fork counters, optimizer ancestry, checkpoints and logit checks.
        with patch.multiple(g90_report, home=home, NEW=NEW, TEST=TEST, sources=sources):
            meta = g90_report.training_record(k)
    else:
        meta = g90_report.training_record("long" if k == "prior" else k)
    batches = history(k)
    if len(batches) != STEPS:
        raise ValueError("partial history")
    if k in NEW:
        if batches[:PRE] != history("prior")[:PRE]:
            raise ValueError("different J pretraining")
        extra = {t: Counter() for t in ("draft", "combat")}
        for b in batches[PRE:]:
            shared = b["transfer"]["shared_delta"]
            if (
                not all(np.isfinite(v) for v in shared.values())
                or min(shared["base.ids.weight"], shared["base.blocks.0.qkv.weight"])
                <= 0
            ):
                raise ValueError("no transfer")
            if ("local91" in b) != (k == "full"):
                raise ValueError("wrong auxiliary scope")
            for tag, record in b.get("local91", {}).items():
                expected = record["menus"] * (1 if tag == "combat" else 3)
                if (
                    record["streams"] != expected
                    or len(record["loss"])
                    != (b["steps"] if record.get("informative") else 0)
                    or not np.isfinite(record["loss"]).all()
                    or (tag == "draft" and record["menus"] != b["used_drafts"])
                ):
                    raise ValueError("unverified learnable outcomes")
                extra[tag].update({t: v for t, v in record.items() if t != "loss"})
        meta["local"] = extra
    meta["transfer_by_hero"] = {h: analyze(batches[PRE:], h) for h in HEROES}
    return meta


def verify_training():
    train = {s for group in curriculum() for _, s, *_ in group}
    train.update(r["opening"] for r in load())
    if len(set(TEST)) != len(TEST) or len(TEST) != 1000 or set(TEST) & train:
        raise ValueError("test leakage")
    data = {k: training(k) for k in KEYS}
    if (
        len(
            {
                tuple(rec["weights"]["0"][t] for t in ("build", "combat"))
                for rec in data.values()
            }
        )
        != 1
    ):
        raise ValueError("nonidentical initialization")
    return data


def outcome(r):
    if not 0 <= r["complete_j"] <= 1 or (r["cap"] and r["won"]):
        raise ValueError("invalid terminal record")
    return {
        t: float(r[t])
        for t in (
            "won",
            "act1",
            "act2",
            "met_boss",
            "reached2boss",
            "cleared",
            "floor",
            "complete_j",
            "cap",
            "funded_payoff",
            "burn_hit_redrawn",
            "repeat_chain",
        )
    } | {"joy_win": int(r["won"] and r["complete_j"] >= 0.7)}


def describe(rows, stats):
    sums = {k: sum(r[k] for r in stats) for k in stats[0]}
    wins = [r for r in rows if r["won"]]
    return {
        "n": len(rows),
        "sums": sums,
        "rate": {k: v / len(rows) for k, v in sums.items()},
        "joy_per_win": sums["joy_win"] / len(wins) if wins else None,
        "winning_size": fmean(r["size"] for r in wins) if wins else None,
        "exit": Counter(r["stop"] for r in rows if not r["act1"]),
    }


def save(tag, value):
    p = ROOT / ("graph91" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph91-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g91_audit.py")):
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
        "training": train,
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
            "counts": {
                k: counts(rs, names, vocab).sum(0).astype(int).tolist()
                for k, rs in blocks.items()
            },
            "graph": {k: coverage(blocks[k], lex) for k in ("prior", "shared", "full")},
            "common_size": {
                a + "-" + b: common_size(blocks[a], blocks[b]) for a, b in PAIRS
            },
        }
        stats = {k: [outcome(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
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
