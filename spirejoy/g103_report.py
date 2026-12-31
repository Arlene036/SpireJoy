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
from g101_report import exposure, held_stream, stages
from g101_validation import funnel
from g102_schedule import schedule
from g102_train import sources as control_sources
from g103_eval import file, read
from g103_play import ARMS, KEYS, NEW, PAIRS, TEST, home, stamp
from g103_train import sources
from v8_collect import digest


def roots(batches):
    counter = defaultdict(Counter)
    for b in batches:
        group = b["transfer"]["combat_roots"]
        if len(group) != 4:
            raise ValueError("missing combat streams")
        for label, x in group.items():
            w, j, c, l = zip(*x["outcomes"], strict=True)
            original = b["all_forks"][label]
            if original["attempts"] != len(c) or sum(w) != original["fork_wins"]:
                raise ValueError("broken audit trail")
            if None in c:
                counter[label].update(censored=1)
                continue
            best = max(j)
            combined = np.add(w, j)
            counter[label].update(
                menus=1,
                actions=len(c),
                assisted=int(x["assisted"]),
                joy_separates=int(np.ptp(j) > 1e-7),
                local_separates=int(np.ptp(l) > 0),
                fight_split=int(np.ptp(c) > 0),
                won_split=int(np.ptp(w) > 0),
                wins=sum(w),
                clears=sum(c),
                changed=int(
                    not np.any(
                        (np.asarray(j) >= best - 1e-7)
                        & (combined >= combined.max() - 1e-7)
                    )
                ),
            )
    return counter


def contrast_logs():
    groups = ("control", *NEW)
    log = {
        k: list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
        for k in groups
    }
    base = log["control"]
    for k in NEW:
        if any(
            log[k][0][x] != base[0][x]
            for x in ("source", "paired", "all_forks", "fixed", "maxerr")
        ):
            raise ValueError("unmatched start")
        if any(
            [a[:5] + a[6:] for a in x["paired"]] != [a[:5] + a[6:] for a in y["paired"]]
            for x, y in zip(log[k], base, strict=True)
        ):
            raise ValueError("unmatched job")
    out = {}
    for k in NEW:
        counts = defaultdict(Counter)
        for b in log[k]:
            panel = b["transfer"]["paired_scores"]
            if sum(v["rollouts"] for v in panel.values()) != sum(
                v["attempts"] for v in b["all_forks"].values()
            ):
                raise ValueError("incomplete reward audit")
            for g, c in panel.items():
                counts[g].update(c)
        out[k] = counts
    return out


def extra103(x):
    s = x["paired103"]
    return (
        extra(x)
        | {k + "_score": s[k] for k in ("old", "full", "peak")}
        | {k + "_high": int(s[k] >= 0.70) for k in ("old", "full", "peak")}
        | {
            k + "_joywin": int(x["won"] and s[k] >= 0.70)
            for k in ("old", "full", "peak")
        }
    )


def check_labels(rs):
    out = Counter()
    for x in rs:
        s = x["paired103"]
        if abs(s["old"] - x["complete_j"]) > 1e-7 or s["peak"] < s["full"]:
            raise ValueError("incorrect scoring")
        if "before" not in s or x["won"] or x["cap"]:
            continue
        out["failed_with_prior"] += 1
        for k in ("old", "full", "peak"):
            out[k + "_last_decline"] += int(s[k] < s["before"][k] - 1e-7)
            out[k + "_lost_high"] += int(s[k] < 0.7 <= s["before"][k])
            out[k + "_new_high"] += int(s["before"][k] < 0.7 <= s[k])
    return out


def verify_training():
    def directory(k):
        return home(k) if k in (*NEW, "control") else prior(k)

    def locked(k):
        if k == "control":
            return control_sources("full")
        return sources(k) if k in NEW else fixed_sources(k)

    old = parent.extension

    def extension(key, plan):
        if key == "control":
            with patch.multiple(
                parent, home=lambda _: home("control"), sources=control_sources
            ):
                return old("full", schedule("full"))
        return old(key, schedule("full") if key in NEW else plan)

    with patch.multiple(
        parent,
        home=directory,
        TEST=TEST,
        NEW=("fixed", "control", *NEW),
        sources=locked,
        extension=extension,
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
    info["paired_scores"] = contrast_logs()
    for k in NEW:
        copies = Counter()
        for line in (home(k) / "train.jsonl").read_text().splitlines():
            copies.update(json.loads(line)["transfer"]["copies"])
        if not copies["duplicate"] or copies["mismatch"]:
            raise ValueError("bad public counts")
        training[k]["copies"] = copies
    for name in ("binary", "warm_control", "practice", "fixed", "control", *NEW):
        root = CONTROL if name == "warm_control" else directory(name)
        rows = list(map(json.loads, (root / "train.jsonl").read_text().splitlines()))
        stage = rows[64:] if len(rows) == 128 else rows
        if name in (*NEW, "control"):
            training[name]["combat_roots"] = roots(stage)
        training[name]["exposure"] = exposure(stage)
        training[name]["held_stream"] = held_stream(stage)
    return training, info


def save(tag, value):
    p = ROOT / ("graph103" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def study():
    train, origin = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph103-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g103_audit.py")):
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
                "g101_report.py",
                "g101_validation.py",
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
        stats = {k: [extra103(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
            "terminal_check": {k: check_labels(rs) for k, rs in blocks.items()},
            "progress": {k: funnel(rs) for k, rs in blocks.items()},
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
