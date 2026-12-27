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
from g62_schedule import stamp as fingerprint
from g64_schedule import get
from g65_policy import PRE, STEPS
from g65_policy import info as previous
from g65_report import losses, reach
from g65_schedule import schedule
from g66_broad import broaden
from g66_eval import file, read
from g66_play import BASE, TEST, folder, stamp
from g66_study import active
from g66_train import KEYS, info
from v8_collect import digest

ARMS = active()
MATCHES = [("full", "off"), ("boost", "full")]
CONTRASTS = [
    *MATCHES,
    ("full", "win"),
    ("full", "aux"),
    ("win", "win65"),
    ("deep", "full"),
    ("full", "base"),
    ("full", "bare"),
    ("off", "bare"),
]


def training_record(k, plan):
    m = info(k)
    arm = m["arm"]
    start = m["start"]
    if m["schedule"] != fingerprint(plan):
        raise ValueError("changed curriculum")
    rows = list(map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines()))
    signal = {h: Counter() for h in HEROES}
    buckets = {}
    for i, r in zip(range(start, STEPS), rows, strict=True):
        total = sum(map(Counter, r["cells"].values()), Counter())
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or r["source"]["edges"] != m["weights"][str(start)]["edges"]
            or i in (0, 16, PRE)
            and r["source"] != m["weights"][str(i)]
            or total["pairs"] != 16
            or total["resets"] != (0 if i < PRE else 16)
            or r["reward"] != ("W" if arm == "win" else "J/2" if i < PRE else "(J+W)/2")
            or r["used_drafts"] != total["draft"]
            or r["auxiliary"] != total["combat"]
            or r["sweeps"] != total["draft"] + total["combat"]
            or r["options"] != total["draft_options"] + total["combat_options"]
            or r["winning_options"]
            != (0 if i < PRE and arm != "win" else total["fork_wins"])
            or (not (r["informative"] or r["distinct"]) and r["steps"])
            or (
                arm == "win"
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
    m["phases"] = {
        name: {
            f: sum(x[f] for x in part)
            for f in (
                "observed_drafts",
                "used_drafts",
                "steps",
                "distinct",
                "informative",
                "options",
                "sweeps",
            )
        }
        for name, part in (("pre", rows[: PRE - start]), ("joint", rows[PRE - start :]))
    }
    m["credit"] = sum((Counter(r["credit"]) for r in rows), Counter())
    m["maxerr"] = max(x["maxerr"] for x in rows)
    return m


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(173100000 <= s < 173701000 for s in TEST)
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

    pools = get()
    plan = schedule(pools)
    training = {k: training_record(k, plan) for k in KEYS}
    extra, changes = broaden(pools)
    if "broad" in ARMS:
        for k in ("broad", "bwin"):
            child = training[k] = training_record(k, extra)
            parent = training[child["arm"]]
            if (
                child["weights"]["64"] != parent["weights"]["64"]
                or child["extra"]["adam"] != parent["adam"]
                or child["extra"]["changed"] != changes
            ):
                raise ValueError("wrong stage transfer")
        CONTRASTS.extend([("broad", "full"), ("bwin", "win"), ("broad", "bwin")])
    original = {"aux": previous("full"), "win65": previous("win")}
    if any(
        x["schedule"] != fingerprint(plan)
        or x["weights"]["0"] != training[x["arm"]]["weights"]["0"]
        for x in original.values()
    ):
        raise ValueError("unmatched reference")

    def result(tag):
        p = Path("results/graph66-" + tag + ".json")
        return json.loads(p.read_text()), digest(p)

    validated, check = result("validate")
    audit, verified = result("audit")
    if set(TEST).intersection(s for batch in plan + extra for _, s, *_ in batch):
        raise ValueError("training leakage")
    if (
        len(
            {
                tuple(m["weights"]["0"][t] for t in ("build", "combat"))
                for m in training.values()
                if not m["start"]
            }
        )
        != 1
    ):
        raise ValueError("different starts")

    if audit["panel"] != digest(Path("runs/g62/hold/complete.json")):
        raise ValueError("wrong panel")
    for k in ("base", *training, *original):
        t = digest(folder(ARMS[k]) / "scratch.pt")
        source = (
            (training | original)[k]["tensors"]["160"]
            if k != "base"
            else training["full"]["tensors"]["64"]
        )
        if t != source or validated[k]["model"] != t or audit["weights"][k] != t:
            raise ValueError("wrong checkpoint")
    for k, cfg in ARMS.items():
        if not cfg.greedy and validated[k]["stamp"] != stamp(k):
            raise ValueError("sampler drift")
    report = {
        "panel": result("panel")[1],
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
        "curriculum": result("curriculum")[1],
        "reference": {
            k: {name: a[name] for name in ("history", "weights", "schedule", "tensors")}
            for k, a in original.items()
        },
    }
    Path("results/graph66.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
