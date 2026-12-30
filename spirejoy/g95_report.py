"""Audit the two-stage lineage and report only complete paired, floor-one starts."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_report
import g91_report as previous
import g92_report as controls
import g95_exam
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
from g91_report import COMMUNITY, LEXICON, PRE, ROOT, STEPS, describe
from g92_match import measure
from g92_policy import REPEATS, SIZE
from g92_signal import exposure, influence
from g93_report import conditional_graph, distribution, extra, forks
from g94_report import fork_signal, split_evidence
from g95_eval import file, read
from g95_play import ARMS, KEYS, PAIRS, TEST, home, stamp
from g95_policy import reliability
from g95_train import NEW, sources
from v8_collect import digest


def replicate(records):
    """Opening-level diagnostic, held stream never enters either auxiliary loss."""
    if not records:
        raise ValueError("empty repeat panel")
    cells = Counter()
    values = {}
    for r in records:
        a = np.asarray(r["values"], float)
        if a.ndim != 2 or len(a) != 4 or a.shape[1] < 2:
            raise ValueError("wrong action panel")
        cells.update(menus=1, actions=a.shape[1], rollouts=a.size)
        if not np.isin(a[np.isfinite(a)], (0, 1)).all():
            raise ValueError("nonbinary outcome")
        if not np.isfinite(a).all():
            cells["incomplete"] += 1
            continue
        conf = reliability(a[:3])
        live = bool(np.ptp(a[:3], axis=1).any())
        if live != r["live"] or not np.isclose(conf, r["confidence"]):
            raise ValueError("inconsistent transfer")
        if np.ptp(a[-1]):
            cells["held_varies"] += 1
        if not live:
            continue
        cells["eligible"] += 1
        # Evaluate the mean-clear rule, not the student's selections.
        train = a[:3].mean(axis=0)
        if not np.ptp(train):
            cells["cancelled"] += 1
            continue
        mask = train == train.max()
        diff = mask / mask.sum() - 1 / len(mask)
        test = diff @ a[3]
        bucket = "strong" if conf >= 0.5 else "weak"
        cells.update({bucket: 1, "up": int(test > 1e-9), "down": int(test < -1e-9)})
        for key in (bucket, "all"):
            values.setdefault(key, {}).setdefault(r["seed"], []).append(
                [diff @ train, test, conf]
            )
    return {
        "counts": cells,
        "effects": {
            key: {
                "openings": len(groups),
                **{
                    name: paired(vals)
                    for name, vals in zip(
                        ("fit", "held", "rho"),
                        np.asarray([np.mean(v, 0) for v in groups.values()]).T,
                        strict=True,
                    )
                },
            }
            for key, groups in values.items()
        },
    }


def training(k):
    if k not in NEW:
        return controls.training(k)
    with patch.multiple(
        g90_report,
        home=home,
        NEW=NEW,
        TEST=TEST,
        sources=sources,
        REPEATS=REPEATS,
        FROZEN=FROZEN,
        curriculum=curriculum,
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
            or "survival" in b
            or t["stable"] != (k == "full")
            or not 0 <= t["lost_menus"] <= t["assisted"] == t["eligible"]
            or t["pool"] != t["eligible"] + t["hard"]
            or len(t["records"]) != 4
            or len(t["extra"]) != (REPEATS // 4 if t["bank"] else 0)
            or not np.isfinite(t["extra"]).all()
            or t["bank"] != checks["live"] + sum(r["live"] for r in t["records"])
            or not all(np.isfinite(v) for v in delta.values())
            or min(delta["base.ids.weight"], delta["base.blocks.0.qkv.weight"]) <= 0
            or len(t["conditional"]) != REPEATS
            or not np.isfinite(t["conditional"]).all()
            or not 0 <= t["opportunities"] <= min(t["pool"], SIZE) * REPEATS
        ):
            raise ValueError("different training treatment")
        checks.update(
            draws=min(t["pool"], SIZE) * REPEATS,
            opportunities=t["opportunities"],
            lost_menus=t["lost_menus"],
            hard=t["hard"],
            live=sum(r["live"] for r in t["records"]),
            extra_steps=len(t["extra"]),
            assisted=t["assisted"],
            eligible=t["eligible"],
        )
    rec = [r for b in joint for r in b["transfer"]["records"]]
    meta["replication"] = {
        h: {
            a: replicate(
                [r for r in rec if r["hero"] == h and (a == "all" or r["kind"] == a)]
            )
            for a in ("lead1", "lead2", "all")
        }
        for h in HEROES
    }
    meta["confidence"] = np.mean(
        [b["transfer"]["confidence"] for b in joint], axis=0
    ).tolist()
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
    meta["exposure"] = exposure(joint, curriculum()[PRE:])
    meta["labels"] = {h: influence(joint, h) for h in HEROES}
    meta["menus"] = {h: forks(joint, h) for h in HEROES}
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
    if len({data[k]["tensors"]["64"] for k in ("practice", *NEW)}) != 1:
        raise ValueError("different pretraining tensors")
    return data


def save(tag, value):
    p = ROOT / ("graph95" + ("-" + tag if tag else "") + ".json")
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
        for current, control in (("full", "equal"), ("equal", "practice")):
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
    audit = ROOT / "graph95-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g95_audit.py")):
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
    exam = {k: g95_exam.read(k) for k in g95_exam.STANDARD}
    if any(len({x["menu"] for x in r}) != 1 for r in zip(*exam.values(), strict=True)):
        raise ValueError("different boss entrances")
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {
            s: digest(Path(s))
            for s in ("g94_report.py", "g92_signal.py", "g92_match.py", "g93_report.py")
        },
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
