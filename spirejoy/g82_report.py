"""Validate the full history, paired starts, and independent panels before publishing."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS
from g46_report import stages
from g65_report import losses, reach
from g73_report import aligned, timing
from g75_report import use
from g81_report import credit_effect as derivative
from g82_eval import file, read
from g82_picks import PAIRS as CONTRASTS
from g82_play import ARMS, KEYS, PRE, STEPS, TEST, home, stamp
from g82_train import SAVES, birth, curriculum, info, source_arm
from joyrm.continuation82 import consecutive
from v8_collect import digest


def rows(k):
    return list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))


def credit_effect(scores, v, k):
    w = v.copy()
    w[:, :, 2] = [[consecutive(a[5], a[0]) for a in group] for group in v]
    names = {"a_sensitive": "c_sensitive", "a_shift_l1": "c_shift_l1"}
    return {names.get(t, t): x for t, x in derivative(scores, w, k).items()}


def training_record(k):
    m = info(k)
    plan = curriculum(k)
    with TemporaryDirectory() as d:
        net = birth(k)
        if net.export(Path(d)) != m["weights"]["0"]:
            raise ValueError("not the specified random initialization")
    m["parameters"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    records = rows(k)
    source = Path("runs/g75") / source_arm(k) / "train.jsonl"
    if records[:PRE] != list(map(json.loads, source.read_text().splitlines()[:PRE])):
        raise ValueError("pretraining mismatch")
    if set(TEST).intersection(s for batch in plan for _, s, *_ in batch):
        raise ValueError("overlapping openings")
    phases = {"pre": Counter(), "joint": Counter()}
    by = {}
    unique = {}
    for i, r in zip(range(STEPS), records, strict=True):
        pre = i < PRE
        phase = "pre" if pre else "joint"
        t = phases[phase]
        total = Counter()
        for label, group in r["cells" if pre else "forks"].items():
            total.update(group)
            if not pre:
                by.setdefault("sweeps/" + label, Counter()).update(group)
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or (i in SAVES and r["source"] != m["weights"][str(i)])
            or r["source"]["edges"] != m["weights"]["0"]["edges"]
            or total["pairs"] != 16
            or sum(bool(v[3]) for v in plan[i]) != (0 if pre else 10)
            or r["reward"]
            != (
                "W"
                if k == "win"
                else "J/2"
                if pre
                else "(J+W)/2"
                if k == "strict"
                else "(J+W)/2 + C/2 on forks"
            )
            or r["used_drafts"] != len(r["outcomes"])
            or r["sweeps"]
            != (total["draft"] + total["combat"] if pre else total["menus"])
            or r["options"]
            != (
                total["draft_options"] + total["combat_options"]
                if pre
                else total["options"]
            )
        ):
            raise ValueError((k, i, "invalid training record"))
        t.update(
            {
                a: r[a]
                for a in (
                    "steps",
                    "options",
                    "used_drafts",
                    "observed_drafts",
                    "sweeps",
                    "auxiliary",
                    "informative",
                    "distinct",
                )
            }
        )
        t.update(
            raw_wins=total["wins"], fork_wins=total["fork_wins"], caps=total["caps"]
        )
        if not pre:
            t.update(
                {
                    a: total[a]
                    for a in (
                        "pass1",
                        "pass2",
                        "act_diff",
                        "win_diff",
                        "pair_act_diff",
                        "attempts",
                    )
                }
            )
        for a in r["outcomes"]:
            n = a["options"]
            v = np.asarray(a["values"]).reshape(1 if pre else 2, n, 6)
            if not np.isfinite(v).all() or not np.isin(v[:, :, 0], [0, 1]).all():
                raise ValueError("invalid outcomes")
            w = v[:, :, 0]
            label = phase + "/" + a["hero"] + "/" + a["phase"]
            counters = by.setdefault(label, Counter())
            unique.setdefault(label, set()).add(a["opening"])
            change = int(np.ptp(w.mean(0)) > 0)
            signals = {} if pre else credit_effect(a["scores"], v, k)
            for z in (counters, t):
                z.update(signals)
                z.update(
                    draft_wins=int(w.sum()),
                    draft_changes=change,
                    draft_rollouts=w.size,
                    menus=1,
                )
    for label, starts in unique.items():
        by[label]["openings"] = len(starts)
    m["source"] = {
        str(Path(t).relative_to(Path.cwd())) if Path(t).is_absolute() else t: v
        for t, v in m["source"].items()
    }
    counts = {}
    for rec in records[PRE:]:
        for group, row in rec["consecutive"].items():
            if len(row) != 6 or not (
                0 <= row[3] <= row[2] <= row[1] and max(row[4:]) <= row[0]
            ):
                raise ValueError("bad return counts")
            counts.setdefault(group, Counter()).update(
                dict(
                    zip(
                        ("menus", "trials", "first", "both", "c_diff", "win_diff"),
                        row,
                        strict=True,
                    )
                )
            )
    if sum(x["trials"] for x in counts.values()) != phases["joint"]["attempts"]:
        raise ValueError("incomplete sweep record")
    m["consecutive"] = counts
    m.update(phases=phases, breakdown=by, maxerr=max(r["maxerr"] for r in records))
    return m


def result(tag):
    p = Path("results/graph82-" + tag + ".json")
    return json.loads(p.read_text()), digest(p)


def main():
    data = {k: read(k) for k in ARMS}
    if len(set(TEST)) != len(TEST) or len(TEST) != 1000:
        raise ValueError("wrong evaluation split")
    vocab = load_vocab()
    summary = {
        k: {h: cell(rs, vocab) for h, rs in by.items()} for k, by in data.items()
    }
    training = {k: training_record(k) for k in KEYS}
    if (
        len(
            {
                tuple(m["weights"]["0"][t] for t in ("build", "combat"))
                for m in training.values()
            }
        )
        != 1
    ):
        raise ValueError("different starts")
    left, right = rows("full"), rows("strict")
    if left[:PRE] != right[:PRE] or any(
        left[PRE][t] != right[PRE][t] for t in ("source", "forks", "outcomes")
    ):
        raise ValueError("unmatched first update")
    audit, verified = result("audit")
    if audit["panel"] != result("panel")[1] or any(
        audit["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("different actors")
    usage = {
        k: {"records": digest(file(k)), "heroes": {h: use(rs) for h, rs in by.items()}}
        for k, by in data.items()
    }
    Path("results/graph82-usage.json").write_text(encode(usage) + "\n")
    choices = {
        "source": digest(file("full")),
        "audit": verified,
        "panel": audit["panel"],
        "heroes": {
            h: {"fixed": r["fixed"], "gap": r["gap"]}
            for h, r in audit["heroes"].items()
        },
    }
    Path("results/graph82-choices.json").write_text(encode(choices) + "\n")
    report = {
        "source": digest(Path(__file__)),
        "second": {
            k: {h: losses(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "cells": summary,
        "boss3": {k: {h: reach(rs) for h, rs in by.items()} for k, by in data.items()},
        "stages": {
            k: {h: stages(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "timing": {k: {h: timing(rs) for h, rs in z.items()} for k, z in data.items()},
        "paired_records": {
            k: {h: aligned(data["full"][h], data[k][h]) for h in HEROES}
            for k in ARMS
            if k != "full"
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
                    "pools": sum((Counter(r["audit"]) for r in rs), Counter()),
                    "resource": sum((Counter(r["resource48"]) for r in rs), Counter()),
                    "discard_windows": sum(
                        (Counter(r["choices44"]) for r in rs), Counter()
                    ),
                }
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in CONTRASTS
        },
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": verified,
        "early_exits": {
            k: {
                h: Counter(r["stop"] for r in rs if not r["act1"])
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "bank": result("pool")[1],
        "exam": result("exam")[1],
        "training": training,
        "panel": result("panel")[1],
    }
    Path("results/graph82.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
