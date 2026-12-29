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
from g76_train import files
from g83_train import SAVES, birth, curriculum
from g85_bank import FROZEN, schedule
from g85_eval import file, read
from g85_picks import PAIRS as CONTRASTS
from g85_play import ARMS, KEYS, PRE, STEPS, TEST, home, stamp
from g85_train import BIN, PLAN, sources
from v8_collect import digest


def rows(k):
    return list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))


def training_record(k):
    if k in ("strict", "win", "full"):
        from g84_report import training_record as original

        m = original(k)
        if k == "full":
            m["history"] = m["log"]
        return {
            t: m[t]
            for t in ("parameters", "maxerr", "weights", "tensors", "history", "phases")
        }
    root = home(k)
    m = json.loads((root / "complete.json").read_text())
    if (
        m["actor"] != k
        or m["log"] != digest(root / "train.jsonl")
        or m["sources"] != sources()
        or m["plan"] != digest(FROZEN if k == "late" else PLAN)
        or m["runner"] != digest(BIN)
        or m["pre_runner"] != digest(BIN)
    ):
        raise ValueError("different training files")
    with TemporaryDirectory() as d:
        net = birth(k)
        if net.export(Path(d)) != m["weights"]["0"]:
            raise ValueError("different random initialization")
    plan = curriculum("full")
    if k == "late":
        plan, _ = schedule(plan)
    if set(TEST).intersection(s for group in plan for _, s, *_ in group):
        raise ValueError("training overlapped evaluation")
    tensors = {}
    for i in SAVES:
        path = root / f"step{i}"
        if files(path) != m["weights"][str(i)]:
            raise ValueError("different export")
        tensors[str(i)] = digest(path / "scratch.pt")
    records = rows(k)
    phases = {"pre": Counter(), "joint": Counter()}
    seen = 0
    for i, r in zip(range(STEPS), records, strict=True):
        pre = i < PRE
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or (i in SAVES and r["source"] != m["weights"][str(i)])
            or r["source"]["edges"] != m["weights"]["0"]["edges"]
            or sum(bool(x[3]) for x in plan[i]) != (0 if pre else 10)
            or r["reward"] != ("J/2" if pre else "(J+W)/2")
            or ("replay" in r) == pre
            or len(r["outcomes"]) != r["used_drafts"]
        ):
            raise ValueError("inconsistent batch")
        dest = phases["pre" if pre else "joint"]
        dest.update(
            {
                t: r[t]
                for t in (
                    "sweeps",
                    "options",
                    "steps",
                    "observed_drafts",
                    "used_drafts",
                )
            }
        )
        for item in r["outcomes"]:
            n = item["options"]
            x = np.asarray(item["values"]).reshape(1 if pre else 4, n, 6)
            if not np.isfinite(x).all():
                raise ValueError("missing value")
            dest.update(
                draft_rollouts=x[:, :, 0].size,
                draft_wins=int(x[:, :, 0].sum()),
                draft_changes=int(np.ptp(x[:, :, 0].mean(0)) > 0),
            )
        if not pre:
            u = r["replay"]
            if (
                u["old"] != min(seen, 22)
                or u["total"] != seen + u["new"]
                or u["new"] > r["used_drafts"]
                or len(u["ce"]) != r["steps"]
                or not np.isfinite(u["ce"]).all()
            ):
                raise ValueError("wrong replay schedule")
            dest.update(current=u["new"], old=u["old"])
            seen = u["total"]
            for counts in r["forks"].values():
                dest.update(
                    {k: counts[k] for k in ("attempts", "wins", "pairs", "caps")}
                )
    return {
        **m,
        "tensors": tensors,
        "phases": phases,
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "maxerr": max(r["maxerr"] for r in records),
    }


def result(tag):
    p = Path("results/graph85-" + tag + ".json")
    return json.loads(p.read_text()), digest(p)


def decision_signal(arm):
    # Full clears in restored continuations are training evidence only.
    out = {h: Counter() for h in HEROES}
    for batch in rows(arm)[PRE:]:
        for r in batch["outcomes"]:
            wins = np.asarray(r["values"]).reshape(4, r["options"], 6)[:, :, 0]
            out[r["hero"]].update(
                menus=1,
                rollouts=wins.size,
                wins=int(wins.sum()),
                distinct=int(np.ptp(wins.mean(0)) > 0),
                alternate=int(np.ptp(wins[1:].mean(0)) > 0),
            )
        for name, vals in batch["forks"].items():
            h, k = name.split("/")
            if k not in ("lead1", "lead2", "boss"):
                continue
            for j in ("pairs", "options", "fork_wins", "win_diff", "wins"):
                out[h][k + "_" + j] += vals[j]
    return out


def concentration(k):
    """How many distinct starts supply any win contrast for the new loss?"""
    roots = {h: Counter() for h in HEROES}
    boss = {h: Counter() for h in HEROES}
    out = {h: Counter() for h in HEROES}
    plan = curriculum("full")
    if k == "late":
        plan, _ = schedule(plan)
    for batch, tasks in zip(rows(k)[PRE:], plan[PRE:], strict=True):
        for r in batch["outcomes"]:
            h = r["hero"]
            z = np.asarray(r["values"]).reshape(4, r["options"], 6)
            cards = np.asarray(r["kinds"]) == 17
            if cards.sum() < 2:
                continue
            y = z[1:, cards, :2]
            binary = y[:, :, 0].mean(0)
            varies = bool(np.ptp(binary) > 0)
            if varies:
                roots[h][r["opening"]] += 1
            out[h].update(
                eligible=int(np.ptp(y.mean((0, 2))) >= 1e-8),
                card_only_diff=int(varies),
                card_wins=int(y[:, :, 0].sum()),
                card_trials=int(binary.size * 3),
                early_diff=int(varies and r["act"] == 1),
                middle_diff=int(varies and r["act"] == 2),
                late_diff=int(varies and r["act"] == 3),
            )
        for h, s, label, *_ in tasks:
            if label == "boss":
                row = batch["forks"][h + "/boss"]
                if row["pairs"] != 1:
                    raise ValueError("ambiguous fork")
                if row["win_diff"]:
                    boss[h][s] += 1
    for h in HEROES:
        out[h].update(
            starts_with_card_signal=len(roots[h]),
            largest_card_source=max(roots[h].values(), default=0),
            starts_with_boss_signal=len(boss[h]),
            largest_boss_source=max(boss[h].values(), default=0),
        )
    return out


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
    if any(
        any(r[k] != b[k] for k in r)
        for r, b in zip(left[:PRE], right[:PRE], strict=True)
    ) or any(left[PRE][t] != right[PRE][t] for t in ("source", "forks", "outcomes")):
        raise ValueError("unmatched first update")
    for arm in ("rank", "flat", "late"):
        sample = rows(arm)
        if sample[:PRE] != left[:PRE] or any(
            sample[PRE][t] != left[PRE][t] for t in ("source", "forks", "outcomes")
        ):
            raise ValueError("stage-one replay failed")
    audit, verified = result("audit")
    if audit["panel"] != result("panel")[1] or any(
        audit["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("different actors")
    usage = {
        k: {"records": digest(file(k)), "heroes": {h: use(rs) for h, rs in by.items()}}
        for k, by in data.items()
    }
    Path("results/graph85-usage.json").write_text(encode(usage) + "\n")
    choices = {
        "source": digest(file("full")),
        "audit": verified,
        "panel": audit["panel"],
        "heroes": {h: r["fresh"]["changes"] for h, r in audit["heroes"].items()},
    }
    Path("results/graph85-choices.json").write_text(encode(choices) + "\n")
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
            k: {h: aligned(data["rank"][h], data[k][h]) for h in HEROES}
            for k in ARMS
            if k != "rank"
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
        "bank": result("bank")[1],
        "barrier": result("barrier")[1],
        "training": training,
        "concentration": {k: concentration(k) for k in ("rank", "late", "flat")},
        "signal_by_hero": {k: decision_signal(k) for k in KEYS},
        "panel": result("panel")[1],
    }
    Path("results/graph85.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
