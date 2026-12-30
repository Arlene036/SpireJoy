"""Audit the two-stage lineage and report only complete paired, floor-one starts."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_report
import g91_report as previous
import g92_report as controls
import g96_exam
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g84_policy import TEMP
from g85_conflict import coverage
from g86_picks import common_size
from g87_schedule import curriculum
from g88_bank import load
from g90_credit import analyze
from g91_report import COMMUNITY, LEXICON, PRE, ROOT, STEPS, describe
from g92_match import measure
from g92_policy import REPEATS, SIZE
from g92_signal import influence
from g93_report import conditional_graph, distribution, extra, forks
from g94_report import fork_signal, split_evidence
from g96_eval import file, read
from g96_play import ARMS, KEYS, PAIRS, TEST, home, stamp
from g96_reach import run
from g96_schedule import INFO, NEW, planfile, planned, select, signature
from g96_schedule import read as original
from g96_train import sources
from v8_collect import digest


def exposure(batches, plan):
    """Keep track of real versus restored wins even for repeated slot names."""
    win = Counter()
    slots = Counter()
    n = 0
    fresh = 0
    groups = {}
    for i, (b, roots) in enumerate(zip(batches, plan, strict=True)):
        pairs = b["roots96"]
        if len(pairs) != 32 or len(roots) != 16:
            raise ValueError("unpaired runs")
        for j, x in enumerate(pairs):
            hero, s, k, cut, _ = roots[j // 2]
            if (x["hero"], x["opening"], x["kind"], x["restart"]) != (
                hero,
                s,
                k,
                len(cut),
            ):
                raise ValueError("wrong start")
            if j // 2 % 8 >= 5 and x["raw"] != signature(i, hero)[j // 2 % 8 - 5]:
                raise ValueError("raw mismatch")
            n += 1
            if x["won"]:
                win[hero, s] += 1
                slots[hero + "/" + k] += 1
                fresh += int(not cut)
            if j % 2 == 0:
                c = groups.setdefault(hero + "/" + k, Counter())
                c.update(
                    pairs=1,
                    branches_won=x["fork_wins"]
                    * (4 if k in ("draft", "early", "middle", "late") else 1),
                    informative=int(x["fork_varies"]),
                )
        if sum(x["won"] for x in pairs) != sum(r["wins"] for r in b["forks"].values()):
            raise ValueError("outcome mismatch")
    return {
        "starts": n,
        "wins": sum(win.values()),
        "unique": len(win),
        "counts": sorted(win.values(), reverse=True),
        "source_slots": slots,
        "fresh": fresh,
        "forks": groups,
    }


def by_act(batches, hero):
    """How much does card CE discriminate among new restored options at each depth?"""
    out = {}
    for act in (2, 3):
        rows = [
            r
            for b in batches
            for r in b["outcomes"]
            if r["phase"] in ("middle", "late")
            and r["hero"] == hero
            and r["act"] == act
        ]
        gaps = []
        stats = Counter()
        for r in rows:
            card = np.asarray(r["kinds"]) == 17
            if sum(card) < 2:
                stats["too_few"] += 1
                continue
            pay = np.asarray(r["values"]).reshape(4, len(card), 6)[1:, card]
            rwd = pay[:, :, :2].mean(-1)
            mean = rwd.mean(0)
            diff = float(np.ptp(mean))
            q = np.exp((mean - mean.max()) / TEMP)
            q /= q.sum()
            stats.update(
                count=1,
                flat=int(diff < 1e-8),
                near_uniform=int(q.max() - 1 / len(q) < 0.05),
            )
            gaps.append(
                [
                    diff,
                    float(np.ptp(pay[:, :, 1].mean(0))),
                    float(np.ptp(pay[:, :, 3].mean(0))),
                    q.max() - 1 / len(q),
                ]
            )
        out[str(act)] = {
            "counts": stats,
            "medians": np.median(gaps, axis=0).tolist() if gaps else None,
        }
    return out


def training(k):
    if k not in NEW:
        return controls.training(k)
    with patch.multiple(
        g90_report,
        home=home,
        NEW=NEW,
        TEST=TEST,
        sources=lambda: sources(k),
        REPEATS=REPEATS,
        FROZEN=planfile(k),
        curriculum=lambda: planned(k),
    ):
        meta = g90_report.training_record(k)
    batches = list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
    if len(batches) != STEPS:
        raise ValueError("partial history")
    joint = batches[PRE:]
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
    meta["by_act"] = {h: by_act(joint, h) for h in HEROES}
    meta["split"] = {h: split_evidence(joint, h) for h in HEROES}
    meta["fork_signal"] = fork_signal(joint)
    if (
        sum(
            c["actual_wins"] + c["other_wins"] + c["held_wins"]
            for c in meta["fork_signal"].values()
        )
        != meta["phases"]["joint"]["draft_wins"]
    ):
        raise ValueError("unaccounted victories")
    meta["conditional"] = checks
    meta["transfer_by_hero"] = {h: analyze(joint, h) for h in HEROES}
    meta["exposure"] = exposure(joint, planned(k)[PRE:])
    meta["labels"] = {h: influence(joint, h) for h in HEROES}
    meta["menus"] = {h: forks(joint, h) for h in HEROES}
    return meta


def verify_training():
    train = {s for group in curriculum() for _, s, *_ in group}
    train.update(r["opening"] for r in load())
    if len(set(TEST)) != len(TEST) or len(TEST) != 1000 or set(TEST) & train:
        raise ValueError("test leakage")
    rows = run()
    check, summary = select(rows, original())
    if json.loads(encode(summary)) != json.loads(INFO.read_text())["stats"] or any(
        json.loads(encode(check[k])) != planned(k) for k in NEW
    ):
        raise ValueError("unverified curriculum")
    if set(TEST) & {x["opening"] for x in original()}:
        raise ValueError("practice leakage")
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
    if len({data[k]["tensors"]["64"] for k in ("practice", *NEW)}) != 1:
        raise ValueError("different pretraining tensors")
    return data


def save(tag, value):
    p = ROOT / ("graph96" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def effects(stats):
    """Pair training and inference effects with and without search on identical starts."""
    out = {}
    for k in ("act1", "act2", "complete_j", "won"):
        x = {
            a: np.array([r[k] for r in rows], dtype=float) for a, rows in stats.items()
        }
        out[k] = {}
        for current, control in (("full", "mixed"), ("mixed", "practice")):
            four = x[current] - x[control]
            raw = x[current + "_net"] - x[control + "_net"]
            out[k][current + "-" + control] = {
                "network": paired(raw),
                "at_four": paired(four),
                "interaction": paired(four - raw),
            }
    return out


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph96-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g96_audit.py")):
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
    exam = {k: g96_exam.read(k) for k in g96_exam.STANDARD}
    if any(len({x["menu"] for x in r}) != 1 for r in zip(*exam.values(), strict=True)):
        raise ValueError("different boss entrances")
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {
            s: digest(Path(s))
            for s in ("g94_report.py", "g92_signal.py", "g92_match.py", "g93_report.py")
        },
        "training": train,
        "reach": digest(INFO),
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
            "search": effects(stats),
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
