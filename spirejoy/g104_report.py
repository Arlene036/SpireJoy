"""Audit the origin of both towers before aggregating paired trials."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g97_report as parent
from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g88_policy import PRIVATE
from g91_report import COMMUNITY, LEXICON, ROOT, describe
from g92_match import measure
from g93_report import conditional_graph, distribution
from g97_nav import OUT
from g98_play import home as prior
from g98_report import extra, lineage, prefix
from g98_stages import PATHS
from g101_report import exposure, held_stream, stages
from g101_validation import funnel
from g102_train import sources as control_sources
from g103_report import roots
from g104_eval import file, read
from g104_play import ARMS, CELLS, KEYS, PAIRS, TEST, home, stamp
from g104_screen import records
from g104_train import SCOPE, schedule, sources
from v8_collect import digest


def screen():
    source = records()
    lookup = {(r[0], r[1], r[3]): r for r in source}
    if len(lookup) != len(source):
        raise ValueError("duplicate training candidates")
    out = {}
    plan = schedule("full")[104:]
    for h in HEROES:
        group = [r for r in source if r[0] == h]
        selected = [
            lookup[h, s, len(prefix)]
            for batch in plan
            for hero, s, kind, prefix, _ in batch
            if hero == h and kind == "lead2"
        ]
        if len({r[1] for r in selected}) != len(plan) or any(r[-1] for r in selected):
            raise ValueError("invalid screen")
        out[h] = {
            label: {
                "menus": len(rows),
                "trials": sum(2 * r[4] for r in rows),
                "rooms": Counter(r[2] for r in rows),
                "split_streams": Counter(r[5] for r in rows),
                "caps": sum(r[-1] for r in rows),
            }
            for label, rows in (("all", group), ("selected", selected))
        }
    return out


def matched(log):
    for a, b in (("private", "control"), ("full", "hard")):
        if any(
            log[a][0][k] != log[b][0][k]
            for k in ("source", "paired", "all_forks", "fixed", "maxerr")
        ):
            raise ValueError("unmatched first batch")
    for k in CELLS[1:]:
        for x, y in zip(log[k], log["control"], strict=True):
            for u, v in zip(x["paired"], y["paired"], strict=True):
                ix = (
                    [0, 2, 3, 6]
                    if k in ("hard", "full") and u[3] == "lead2"
                    else [0, 1, 2, 3, 4, 6]
                )
                if any(u[j] != v[j] for j in ix):
                    raise ValueError("changed unplanned task")
    for k, rows in log.items():
        for x in rows:
            t = x["transfer"]
            if k in SCOPE:
                if not t["updated"] or not all(
                    s.startswith(PRIVATE) for s in t["updated"]
                ):
                    raise ValueError("transfer leaked")
            elif not any(t["shared_delta"].values()):
                raise ValueError("expected shared update")


def verify_training():
    def directory(k):
        return home(k) if k in CELLS else prior(k)

    old = parent.extension

    def extension(k, _):
        if k == "control":
            with patch.multiple(
                parent, home=lambda _: home("control"), sources=control_sources
            ):
                return old("full", schedule("control"))
        return old(k, schedule(k))

    with patch.multiple(
        parent,
        home=directory,
        TEST=TEST,
        NEW=CELLS,
        sources=sources,
        extension=extension,
    ):
        training = parent.verify_training()
    weights = {k: identity(v) for k, v in PATHS.items()}
    if (
        weights["start"] != training["practice"]["weights"]["0"]
        or weights["joy64"] != training["practice"]["weights"]["64"]
        or weights["win64"] != training["binary"]["weights"]["64"]
    ):
        raise ValueError("different origin")
    info = lineage(weights)
    info["screen"] = screen()
    log = {}
    for k in KEYS:
        rows = list(
            map(json.loads, (directory(k) / "train.jsonl").read_text().splitlines())
        )
        stage = rows[64:] if len(rows) == 128 else rows
        training[k]["exposure"] = exposure(stage)
        training[k]["held_stream"] = held_stream(stage)
        if k not in CELLS:
            continue
        log[k] = stage
        training[k]["combat_roots"] = roots(stage)
        copies = Counter()
        for x in stage:
            copies.update(x["transfer"]["copies"])
        if not copies["duplicate"] or copies["mismatch"]:
            raise ValueError("bad public counts")
        training[k]["copies"] = copies
    matched(log)
    return training, info


def interaction(stats):
    return {
        t: paired(
            [
                v[t] - w[t] - x[t] + y[t]
                for v, w, x, y in zip(
                    *(stats[k] for k in ("full", "hard", "private", "control")),
                    strict=True,
                )
            ]
        )
        for t in TARGETS
    }


TARGETS = (
    "act1",
    "act2",
    "won",
    "joy_win",
    "complete_j",
    "ending_size",
    "reached2boss",
)


def save(tag, value):
    p = ROOT / ("graph104" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def study():
    import torch

    from g100_wins import review
    from g104_play import settings

    torch.set_num_threads(1)
    train, origin = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph104-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g104_audit.py")):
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
                "g100_wins.py",
                "g103_report.py",
                "g104_train.py",
                "g104_screen.py",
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
        "verified_wins": [
            review(k, x, settings)
            for k, by in results.items()
            for rs in by.values()
            for x in rs
            if x["won"]
        ],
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
            "interaction": interaction(stats),
            "progress": {k: funnel(rs) for k, rs in blocks.items()},
            "reward": {k: distribution(rs) for k, rs in blocks.items()},
            "cells": {k: describe(rs, stats[k]) for k, rs in blocks.items()},
            "comparisons": {
                a + "-" + b: {
                    t: paired(
                        [x[t] - y[t] for x, y in zip(stats[a], stats[b], strict=True)]
                    )
                    for t in TARGETS
                }
                for a, b in PAIRS
            },
        }
    summary["picks"] = save("choices", picks)
    save("", summary)
    print("Verified", len(ARMS) * len(HEROES) * len(TEST), "starts")


if __name__ == "__main__":
    study()
