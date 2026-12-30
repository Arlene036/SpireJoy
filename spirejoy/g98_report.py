"""Check scratch lineage, training exposure and paired A10 outcomes."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g97_report as parent
import g98_eval as live
import g98_stages as stages
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g91_report import COMMUNITY, LEXICON, ROOT, describe
from g92_match import measure
from g93_report import conditional_graph, distribution
from g93_report import extra as inherited
from g97_joint import schedule
from g97_nav import OUT
from g98_bank import INDEX
from g98_eval import file
from g98_play import ARMS as CURRENT
from g98_play import KEYS, NEW, PRACTICE, TEST, corrected, home
from g98_play import PAIRS as MATCH
from g98_train import EXTRA as STEPS
from g98_train import sources
from v8_collect import digest

BASE = live.BASE
ARMS = CURRENT | stages.ARMS
PAIRS = [
    *MATCH,
    ("joy64", "win64"),
    ("joy64", "start"),
    ("practice", "joy64"),
    ("practice", "binary"),
    ("binary", "win64"),
]
base = parent.extension


def settings(k, h, s, audit=True):
    return (stages if k in stages.ARMS else live).settings(k, h, s, audit)


def stamp(k):
    return (stages if k in stages.ARMS else live).stamp(k)


def read(k):
    return (stages if k in stages.ARMS else live).read(k)


def extension(k, plan):
    info = base(k, plan)
    stats = Counter()
    losses = []
    positions = set()
    for line in (home(k) / "train.jsonl").read_text().splitlines():
        batch = json.loads(line)
        t = batch["transfer"]
        stats.update(t["copies"])
        positions.add(t["positions"])
        loss = t.get("extra98", [])
        if len(loss) != (STEPS if k in PRACTICE else 0) or not np.isfinite(loss).all():
            raise ValueError("incomplete practice")
        losses.extend(loss)
    if (
        len(positions) != 1
        or bool(next(iter(positions))) != (k in PRACTICE)
        or not stats["duplicate"]
        or (corrected(k) and stats["mismatch"] != 0)
    ):
        raise ValueError("inconsistent copies or practice")
    info.update(
        copies=stats,
        extra_steps=len(losses),
        practice_act=PRACTICE.get(k),
        practice_menus=positions.pop(),
        mean_loss=float(np.mean(losses)) if losses else None,
    )
    return info


def phase(batches, expected):
    totals = Counter()
    for b in batches:
        if b["reward"] != expected:
            raise ValueError("wrong reward stage")
        totals.update(
            batches=1, steps=b["steps"], sweeps=b["sweeps"], drafts=b["used_drafts"]
        )
        for m in b["outcomes"]:
            n = m["options"]
            y = np.asarray(m["values"]).reshape(-1, n, 6)
            if len(y) not in (1, 4) or not np.isin(y[:, :, 0], [0, 1]).all():
                raise ValueError("wrong reward panel")
            w, j = y[:, :, :2].mean(0).T
            totals.update(
                draft_menus=1,
                win_diff=int(np.ptp(w) > 0),
                joy_diff=int(np.ptp(j) > 1e-7),
                streams=len(y),
                disjoint=int(
                    not ((j >= j.max() - 1e-7) & (w + j >= (w + j).max() - 1e-7)).any()
                ),
            )
        if "forks" in b:
            for row in b["forks"].values():
                totals.update(live_menus=row["menus"], live_win_diff=row["win_diff"])
    return totals


def lineage(results):
    import torch

    from g86_warm import fresh

    with patch.object(
        torch, "load", side_effect=AssertionError("unexpected checkpoint")
    ):
        net, _ = fresh()
    initial = net.state_dict()
    saved = torch.load(stages.PATHS["start"] / "scratch.pt", weights_only=True)
    if initial.keys() != saved.keys() or any(
        not torch.equal(x, saved[k]) for k, x in initial.items()
    ):
        raise ValueError("random init mismatch")
    data = {
        "recreated_tensors": len(initial),
        "same_initial_replay": results["start"] == results["win64"],
    }
    for k in ("binary", "practice"):
        path = home(k) / "train.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != 128 or [b["step"] for b in rows] != list(range(1, 129)):
            raise ValueError("invalid training history")
        data[k] = {
            "log": digest(path),
            "pre": phase(rows[:64], "W" if k == "binary" else "J/2"),
            "post": phase(rows[64:], "W" if k == "binary" else "(J+W)/2"),
        }
    return data


def verify_training():
    prior = base("full", schedule())
    with patch.multiple(
        parent, home=home, TEST=TEST, NEW=NEW, sources=sources, extension=extension
    ):
        data = parent.verify_training()
    data["bridge"] = prior
    for k, model, step in [
        ("start", "practice", "0"),
        ("joy64", "practice", "64"),
        ("win64", "binary", "64"),
    ]:
        if stamp(k)["weights"] != data[model]["weights"][step]:
            raise ValueError("wrong stage weights")
    probe = json.loads((ROOT / "graph98-fights.json").read_text())
    if probe["index"] != digest(INDEX):
        raise ValueError("stale combat probe")
    for k, act in PRACTICE.items():
        expected = sum(v[str(act)]["train"]["usable"] for v in probe["heroes"].values())
        if data[k]["practice_menus"] != expected:
            raise ValueError("missing practice")
    return data


def extra(r):
    res = r["resource48"]
    return inherited(r) | {
        "elite_loss": int(r["stop"] == "1_elite" and not r["act1"]),
        "boss_loss": int(r["stop"] == "1_boss" and not r["act1"]),
        "entered_second": int(r["exit59"]["entered"]),
        "three_second": int(r["exit59"]["cleared"] >= 3),
        "second_boss_loss": int(r["exit59"]["boss"] and not r["act2"]),
        "ending_size": r["size"],
        "draft_actions": len(r["picks"]),
        **{k: res.get(k, 0) for k in ("map", "camp", "heal", "smith")},
    }


def save(tag, value):
    p = ROOT / ("graph98" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def prefix(left, right):
    """For inference switches, compare only up to the first different choice."""
    from g57_context import soft

    stats = Counter()
    for r, s in zip(left, right, strict=True):
        if (r["hero"], r["opening"]) != (s["hero"], s["opening"]):
            raise ValueError("unmatched game")
        stats["starts"] += 1
        for p, q, x, y in zip(
            r["picks"], s["picks"], r["context57"], s["context57"], strict=False
        ):
            if p[:3] != q[:3] or p[4] != q[4] or x[:2] != y[:2]:
                raise ValueError("state changed before reward action")
            u, v = [soft(np.asarray(a[-1])) for a in (x, y)]
            tv = float(abs(u - v).sum() / 2)
            stats.update(
                menus=1,
                top_flip=int(u.argmax() != v.argmax()),
                tv_sum=tv,
                affected=int(tv > 1e-6),
            )
            if p[3] != q[3]:
                stats.update(diverged=1, act1_delta=int(r["act1"]) - int(s["act1"]))
                break
        else:
            if r["picks"] != s["picks"] or (r["won"], r["floor"], r["complete_j"]) != (
                s["won"],
                s["floor"],
                s["complete_j"],
            ):
                raise ValueError("outcome changed with identical reward decisions")
    return stats


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph98-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g98_audit.py")):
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
                "g94_report.py",
                "g92_signal.py",
                "g92_match.py",
                "g93_report.py",
            )
        },
        "training": train,
        "lineage": lineage(results),
        "navigation": digest(OUT),
        "fights": digest(ROOT / "graph98-fights.json"),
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
            "prefix": {
                a + "-" + b: prefix(blocks[a], blocks[b])
                for a, b in [
                    ("patched", "terminal"),
                    ("fixed", "revert"),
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
