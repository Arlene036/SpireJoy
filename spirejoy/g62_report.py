"""Summarize matched runs. Never treat missing wins as zero conditional highlights."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS, graph_effect
from g46_report import stages
from g56_report import training_record as prefix_log
from g62_eval import file, read
from g62_play import ARMS, stamp
from g62_policy import BASE, REGIMES, STEPS, TEST, info, path
from g62_schedule import get, schedule
from g62_schedule import stamp as fingerprint
from v8_collect import digest

MATCHES = [("full", "off"), ("boost", "full")]
CONTRASTS = [
    *MATCHES,
    ("full", "open"),
    ("full", "base"),
    ("full", "win"),
    ("full", "pure"),
    ("full", "joy"),
    ("open", "base"),
    ("win", "pure"),
    ("joy", "base"),
    ("greedy", "topBase"),
    ("greedy", "topPure"),
    ("greedy", "topWin"),
    ("greedy", "topOpen"),
    ("greedy", "topJoy"),
    ("greedy", "full"),
]


def training_record(k, plan):
    m = info(k)
    if m["schedule"] != fingerprint(plan):
        raise ValueError("changed curriculum")
    rows = list(map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines()))
    signal = {h: Counter() for h in HEROES}
    buckets = {}
    for i, r in zip(range(STEPS), rows, strict=True):
        total = sum(map(Counter, r["cells"].values()), Counter())
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or r["source"]["edges"] != m["weights"]["0"]["edges"]
            or i in (0, 16)
            and r["source"] != m["weights"][str(i)]
            or total["pairs"] != 16
            or total["resets"] != (0 if k in ("open", "pure") else 16)
            or r["sweeps"] != total["draft"] + total["combat"]
            or r["options"] != total["draft_options"] + total["combat_options"]
            or r["winning_options"] != (0 if k == "joy" else total["fork_wins"])
            or (not (r["informative"] or r["distinct"]) and r["steps"])
            or (
                k in ("pure", "win")
                and (
                    r["informative"] != total["different"]
                    or r["distinct"] != total["fork_different"]
                )
            )
        ):
            raise ValueError("invalid update")
        for key, c in r["cells"].items():
            buckets.setdefault(key, Counter()).update(c)
        for j in r["signals"]:
            h, s, _, _, _ = plan[i][j]
            signal[h][s] += 1
    # The local training manifest includes an absolute source path.
    # Publish the same verified digest relative to this project.
    public = {}
    for key, value in m["source"].items():
        name = (
            str(Path(key).relative_to(Path.cwd())) if Path(key).is_absolute() else key
        )
        if public.setdefault(name, value) != value:
            raise ValueError("conflicting code digests")
    m["source"] = public
    m["by_kind"] = buckets
    m["by_hero"] = {}
    for h in HEROES:
        t = Counter()
        for key, c in buckets.items():
            if key.startswith(h + "/"):
                t.update(c)
        m["by_hero"][h] = {
            **t,
            "w_signal_openings": len(signal[h]),
            "w_signal_pairs": sum(signal[h].values()),
            "w_peak": max(signal[h].values(), default=0),
        }
    m["sums"] = {
        metric: sum(x[metric] for x in rows)
        for metric in ("informative", "distinct", "steps", "sweeps", "options")
    }
    m["maxerr"] = max(x["maxerr"] for x in rows)
    return m


def reach(rs):
    return {
        "decisions": sum(r["steps56"] for r in rs),
        "actions": sum(r["trials56"] for r in rs),
        "first": sum(r["bosses3"] >= 1 for r in rs),
        "last": sum(r["bosses3"] >= 2 for r in rs),
        "caps": sum(r["cap"] for r in rs),
    }


def losses(rs):
    reached = [x for x in rs if x["act1"]]
    drops = [x["exit59"] for x in reached if not x["act2"]]
    return {
        "starts": len(reached),
        "entered": sum(x["exit59"]["entered"] for x in reached),
        "met_boss": sum(x["exit59"]["boss"] for x in reached),
        "stops": Counter(r["stop"] or "unknown" for r in drops),
        "prior_clears": Counter(str(r["cleared"]) for r in drops),
        "early": sum(r["stop"] is not None and r["cleared"] < 3 for r in drops),
        "size": sum(x["size"] for x in reached),
        "first": sum(x["exit59"]["cleared"] >= 1 for x in reached),
        "third": sum(x["exit59"]["cleared"] >= 3 for x in reached),
    }


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(165100000 <= s < 165701000 for s in TEST)
    ):
        raise ValueError("wrong split")
    vocab = load_vocab()
    summary = {}
    data = {}
    for k in ARMS:
        by = read(k)
        data[k] = by
        for rs in by.values():
            if len(rs) != 1000 or [r["opening"] for r in rs] != TEST:
                raise ValueError("incomplete panel")
        summary[k] = {h: cell(rs, vocab) for h, rs in by.items()}
        print(
            k,
            [(t["wins"], t["act1"], t["act2"], t["skip"]) for t in summary[k].values()],
            flush=True,
        )

    plan = schedule(get())
    training = {k: training_record(k, plan) for k in REGIMES}

    def result(tag):
        p = Path("results/graph62-" + tag + ".json")
        return json.loads(p.read_text()), digest(p)

    validated, check = result("validate")
    audit, verified = result("audit")
    reset, resets = result("reset")
    transfer, late = result("transfer")
    if (
        reset["schedule"] != fingerprint(plan)
        or transfer["header"]["setup"] != reset["schedule"]
        or audit["panel"] != digest(BASE / "hold/complete.json")
    ):
        raise ValueError("wrong panel")
    for k in ("base", *REGIMES):
        tensor = digest(path(k) / "scratch.pt")
        if (
            transfer["models"][k] != tensor
            or validated[k]["model"] != tensor
            or (k != "base" and audit["weights"][k] != training[k]["tensors"])
        ):
            raise ValueError("wrong model")
    for k, cfg in ARMS.items():
        if not cfg.greedy and validated[k]["stamp"] != stamp(k):
            raise ValueError("sampler drift")
    report = {
        "transfer": late,
        "reset": resets,
        "source": digest(Path(__file__)),
        "second": {
            k: {h: losses(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "validation": check,
        "cells": summary,
        "boss3": {k: {h: reach(rs) for h, rs in by.items()} for k, by in data.items()},
        "stages": {
            k: {h: stages(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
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
        "flips": {
            a + "-" + b: {h: graph_effect(data[a][h], data[b][h]) for h in HEROES}
            for a, b in MATCHES
        },
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": verified,
        "training": training,
        "prefix": prefix_log("wide")["phases"]["pre"],
    }
    Path("results/graph62.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
