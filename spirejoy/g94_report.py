"""Audit the two-stage lineage and report only complete paired, floor-one starts."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_report
import g91_report as previous
import g92_report as controls
import g94_exam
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
from g94_eval import file, read
from g94_play import ARMS, KEYS, PAIRS, TEST, home, stamp
from g94_train import NEW, sources
from v8_collect import digest


def fork_signal(batches):
    """Separate factual actions, the other choices on stream 0 and independent suffixes."""
    results = {}
    for batch in batches:
        for menu in batch["outcomes"]:
            cell = results.setdefault(menu["hero"] + "/" + menu["phase"], Counter())
            n = menu["options"]
            w = np.array(menu["values"]).reshape(4, n, 6)[:, :, 0]
            if not np.isin(w, [0, 1]).all():
                raise ValueError("malformed victory flag")
            j = int(menu["chosen"])
            if not 0 <= j < n:
                raise ValueError("missing factual action")
            cell.update(
                menus=1,
                actions=n,
                rollouts=4 * n,
                actual_wins=int(w[0, j]),
                other_wins=int(w[0].sum() - w[0, j]),
                held_wins=int(w[1:].sum()),
                held_selected_wins=int(w[1:, j].sum()),
                any_win=int(w.any()),
                win_difference=int(np.ptp(w.mean(0)) > 0),
            )
    return results


def split_evidence(batches, hero):
    """How much of a fork advantage replicates on the third extra stream?

    Exclude the factual stream. Average over the three rotations, then within
    opening. Compare the best action (ties split) to uniform on the same menu.
    These are resampled training data, never an independent policy evaluation.
    """
    groups = {}
    count = 0
    for b in batches:
        for item in b["outcomes"]:
            if item["hero"] != hero:
                continue
            n = item["options"]
            x = np.asarray(item["values"], float).reshape(4, n, 6)[1:, :, :3]
            if n < 2 or not np.isfinite(x).all():
                raise ValueError("bad draft outcomes")
            joint = x[:, :, :2].mean(2)
            deltas = []
            for i in range(3):
                train = np.delete(joint, i, axis=0).mean(0)
                mask = train >= train.max() - 1e-9
                diff = mask / mask.sum() - 1 / n
                deltas.append([diff @ train, diff @ joint[i], *(diff @ x[i])])
            groups.setdefault(item["opening"], []).append(np.mean(deltas, axis=0))
            count += 1
    if not count:
        raise ValueError("no draft groups")
    names = ("in_return", "out_return", "out_w", "out_j", "out_acts")
    return {
        "menus": count,
        "openings": len(groups),
        "effects": {
            key: paired(vals)
            for key, vals in zip(
                names,
                np.array([np.mean(v, axis=0) for v in groups.values()]).T,
                strict=True,
            )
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
            or ("lost_menus" in t) != (k == "full")
            or (
                k == "full"
                and not (
                    t["eligible"] == t["assisted"]
                    and 0 <= t["lost_menus"] <= t["eligible"]
                )
            )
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
            lost_menus=t.get("lost_menus", t["assisted"] - t["eligible"]),
            assisted=t["assisted"],
            eligible=t["eligible"],
        )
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
    p = ROOT / ("graph94" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def effects(stats):
    """Pair training and inference effects at each width on identical starts."""
    out = {}
    for k in ("act1", "act2", "complete_j", "won"):
        x = {
            a: np.array([r[k] for r in rows], dtype=float) for a, rows in stats.items()
        }
        out[k] = {}
        for current, control in (("full", "wide"), ("wide", "practice")):
            ten = x[current] - x[control]
            four = x[current + "_four"] - x[control + "_four"]
            raw = x[current + "_net"] - x[control + "_net"]
            out[k][current + "-" + control] = {
                "network": paired(raw),
                "at_four": paired(four),
                "at_ten": paired(ten),
                "interaction": paired(ten - four),
            }
    return out


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph94-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g94_audit.py")):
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
    exam = {k: g94_exam.read(k) for k in g94_exam.STANDARD}
    if any(len({x["menu"] for x in r}) != 1 for r in zip(*exam.values(), strict=True)):
        raise ValueError("different boss entrances")
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {
            s: digest(Path(s))
            for s in ("g92_signal.py", "g92_match.py", "g93_report.py")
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
            "width": effects(stats),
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
