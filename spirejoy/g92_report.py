"""Audit the two-stage lineage and report only complete paired, floor-one starts."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_report
import g91_report as previous
import g92_exam
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g87_schedule import FROZEN, curriculum
from g88_bank import load
from g90_credit import analyze
from g91_report import COMMUNITY, LEXICON, PRE, ROOT, STEPS, describe, outcome
from g92_eval import file, read
from g92_match import measure
from g92_play import ARMS, KEYS, PAIRS, TEST, home, stamp
from g92_policy import REPEATS, SIZE
from g92_reach import mine
from g92_schedule import PLAN, planned
from g92_signal import crossed, exposure, influence
from g92_train import NEW, sources
from v8_collect import digest


def forks(batches, hero):
    """Count changes of the top set. (Opening, offset) can merge distinct states."""
    totals = Counter()
    varied = set()
    seen = set()
    for batch in batches:
        for item in batch["outcomes"]:
            if item["hero"] != hero:
                continue
            key = (item["opening"], item["at"])
            seen.add(key)
            v = np.asarray(item["values"]).reshape(4, item["options"], 6).mean(0)
            w, j = v[:, 0], v[:, 1]
            best = j >= j.max() - 1e-9
            joint = w + j >= (w + j).max() - 1e-9
            if np.ptp(w) > 0:
                varied.add(key)
            totals.update(
                menus=1,
                changes=int(not np.array_equal(best, joint)),
                disjoint=int(not (best & joint).any()),
                third=int(item["act"] == 3),
            )
    return dict(
        totals,
        offsets=len(seen),
        varying_offsets=len(varied),
        varying_openings=len({s for s, _ in varied}),
    )


def training(k):
    if k in NEW:
        with patch.multiple(
            g90_report,
            home=home,
            NEW=NEW,
            TEST=TEST,
            sources=lambda: sources(k),
            REPEATS=REPEATS,
            FROZEN=PLAN if k == "full" else FROZEN,
            curriculum=planned if k == "full" else curriculum,
        ):
            meta = g90_report.training_record(k)
    else:
        meta = previous.training(k)
    batches = list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
    if len(batches) != STEPS:
        raise ValueError("partial history")
    joint = batches[PRE:]
    if k in NEW:
        if batches[:PRE] != previous.history("shared")[:PRE]:
            raise ValueError("different pretraining")
        checks = Counter()
        for b in joint:
            t = b["transfer"]
            delta = t["shared_delta"]
            if (
                "local91" in b
                or not all(np.isfinite(v) for v in delta.values())
                or min(delta["base.ids.weight"], delta["base.blocks.0.qkv.weight"]) <= 0
                or len(t["conditional"]) != REPEATS
                or not np.isfinite(t["conditional"]).all()
                or not 0 <= t["opportunities"] <= min(t["eligible"], SIZE) * REPEATS
            ):
                raise ValueError("different training treatment")
            checks.update(
                draws=min(t["eligible"], SIZE) * REPEATS,
                opportunities=t["opportunities"],
            )
        meta["conditional"] = checks
        meta["transfer_by_hero"] = {h: analyze(joint, h) for h in HEROES}
    if k != "binary":
        meta["exposure"] = exposure(
            joint, (planned() if k == "full" else curriculum())[PRE:]
        )
        meta["labels"] = {h: influence(joint, h) for h in HEROES}
        meta["menus"] = {h: forks(joint, h) for h in HEROES}
    return meta


def verify_training():
    train = {s for group in curriculum() + planned() for _, s, *_ in group}
    train.update(r["opening"] for r in load() + mine())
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


def save(tag, value):
    p = ROOT / ("graph92" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def extra(r):
    return outcome(r) | {
        k: float(r[k])
        for k in ("met_elite", "discard_payoff", "removals", "fights", "steps")
    }


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph92-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g92_audit.py")):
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
    exam = {k: g92_exam.read(k) for k in ("rank", "family", "full", "full_net")}
    if any(len({x["menu"] for x in r}) != 1 for r in zip(*exam.values(), strict=True)):
        raise ValueError("different boss entrances")
    summary = {
        "boss_split": crossed(exam, "clear"),
        "source": digest(Path(__file__)),
        "analyses": {s: digest(Path(s)) for s in ("g92_signal.py", "g92_match.py")},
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
            "fixed_full": measure(blocks["full"], names, vocab),
            "counts": {
                k: counts(rs, names, vocab).sum(0).astype(int).tolist()
                for k, rs in blocks.items()
            },
            "graph": {
                k: coverage(blocks[k], lex) for k in ("shared", "practice", "full")
            },
            "common_size": {
                a + "-" + b: common_size(blocks[a], blocks[b]) for a, b in PAIRS
            },
        }
        stats = {k: [extra(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
            "combat_split": {
                key: crossed(stats, key)
                for key in ("act1", "act2", "won", "complete_j")
            },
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
