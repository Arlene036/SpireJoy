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
from g65_report import losses, reach
from g67_eval import file, read
from g67_play import ARMS, BASE, TEST, folder, stamp
from g67_train import KEYS, info, schedule
from v8_collect import digest

MATCHES = [("full", "off"), ("boost", "full")]
CONTRASTS = [
    *MATCHES,
    ("full", "win"),
    ("full", "free"),
    ("full", "joint"),
    ("full", "base"),
    ("full", "bare"),
    ("off", "bare"),
]


def training_record(k, plan):
    m = info(k)
    arm = m["arm"]
    if arm != ("full" if k in ("free", "joint") else k) or m["start"] != 0:
        raise ValueError("wrong arm")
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
            or total["resets"] != 2 * sum(bool(v[3]) for v in plan[i])
            or r["reward"]
            != (
                "W"
                if arm == "win"
                else "J/2"
                if i < PRE and k != "joint"
                else "(J+W)/2"
            )
            or r["used_drafts"] != total["draft"]
            or r["auxiliary"] != total["combat"]
            or r["sweeps"] != total["draft"] + total["combat"]
            or r["options"] != total["draft_options"] + total["combat_options"]
            or r["winning_options"]
            != (0 if i < PRE and arm != "win" and k != "joint" else total["fork_wins"])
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
    for phase, part in (("pre", rows[:PRE]), ("joint", rows[PRE:])):
        m["phases"][phase].update(
            raw_win_pairs=sum(len(r["signals"]) for r in part),
            draft_excess=sum(r.get("draft_excess", 0) for r in part),
            combat_excess=sum(r.get("combat_excess", 0) for r in part),
            raw_wins=sum(c["wins"] for r in part for c in r["cells"].values()),
            raw_branch_wins=sum(
                c["fork_wins"] for r in part for c in r["cells"].values()
            ),
        )
    pre = [r for r in rows if r["step"] <= PRE]
    if k not in ("joint", "win") and any(
        r["credit"].get(x + "_win_varies", 0) for r in pre for x in ("draft", "combat")
    ):
        raise ValueError("pretraining victory leak")
    m["first_excess"] = {
        d: next((r["step"] for r in rows if r.get(d + "_excess", 0) > 0), None)
        for d in ("draft", "combat")
    }
    m["credit"] = sum((Counter(r["credit"]) for r in rows), Counter())
    m["maxerr"] = max(x["maxerr"] for x in rows)
    return m


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(175100000 <= s < 175701000 for s in TEST)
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

    def result(tag):
        p = Path("results/graph67-" + tag + ".json")
        return json.loads(p.read_text()), digest(p)

    validated, check = result("validate")
    audit, verified = result("audit")
    if set(TEST).intersection(s for batch in plan for _, s, *_ in batch):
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
    for k in ("base", *training):
        t = digest(folder(ARMS[k]) / "scratch.pt")
        source = (
            training[k]["tensors"]["160"]
            if k != "base"
            else training["full"]["tensors"]["64"]
        )
        if t != source or validated[k]["model"] != t or audit["weights"][k] != t:
            raise ValueError("wrong checkpoint")
    for k, cfg in ARMS.items():
        if not cfg.greedy and validated[k]["stamp"] != stamp(k):
            raise ValueError("sampler drift")
    histories = {
        k: list(map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines()))
        for k in KEYS
    }
    divergence = {}
    for key in ("joint", "free"):
        first = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(histories["full"], histories[key], strict=True)
                )
                if a["source"] != b["source"]
            ),
            None,
        )
        if first is not None:
            if not first:
                raise ValueError("initialization mismatch")
            a, b = [histories[k][first - 1] for k in ("full", key)]
            if a["cells"] != b["cells"] or a["signals"] != b["signals"]:
                raise ValueError("unpaired first update")
            divergence[key] = {
                "update": first,
                "paired_w": len(a["signals"]),
                "w_options": [a["winning_options"], b["winning_options"]],
                "excess": [a.get(s + "_excess", 0.0) for s in ("draft", "combat")],
            }
    cross, check_cross = result("cross")
    for k, saved in cross["actors"].items():
        if saved != stamp(k) or any(
            cross["heroes"][h][k + "-" + k][m] != summary[k][h][m]
            for h in HEROES
            for m in ("act1", "act2")
        ):
            raise ValueError("wrong diagonal")
    report = {
        "cross": check_cross,
        "divergence": divergence,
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
        "swap": result("swap")[1],
        "graph": result("graph")[1],
    }
    Path("results/graph67.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
