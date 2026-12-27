"""Summarize matched runs. Never treat missing wins as zero conditional highlights."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import g66_train
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS
from g46_report import stages
from g56_policy import SEED
from g62_schedule import stamp as fingerprint
from g65_report import losses, reach
from g70_eval import file, read
from g70_play import ARMS, BASE, KEYS, PRE, STEPS, TEST, folder, stamp
from g70_schedule import schedule
from g70_train import info, parent
from v8_collect import digest

CONTRASTS = [
    ("full", "win"),
    ("full", "bare"),
    ("full", "base"),
    ("full", "off"),
    ("full", "prior"),
    ("full", "single"),
    ("block", "full"),
    ("off", "bare"),
]


def verify_origin(arm, origin):
    # Re-create the random learner without reading a checkpoint into the model.
    net, opt = g66_train.learner(arm)
    with TemporaryDirectory() as tmp:
        if net.export(Path(tmp)) != origin["weights"]["0"] or opt.state:
            raise ValueError("could not regenerate the original learner")
    return {
        "initialization_rng": SEED,
        "fresh_adam": True,
        "trainable": sum(t.numel() for t in net.parameters() if t.requires_grad),
    }


def training_record(k, plan):
    m = info(k)
    arm = m["arm"]
    if arm != parent(k) or m["start"] != PRE:
        raise ValueError("wrong arm")
    origin = g66_train.info(arm)
    m["init"] = verify_origin(arm, origin)
    m["weights"].update({x: origin["weights"][x] for x in ("0", "16")})
    m["pre_history"] = origin["history"]
    start = 0
    if m["schedule"] != fingerprint(plan):
        raise ValueError("changed curriculum")
    rows = list(map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines()))
    prefix = list(
        map(
            json.loads,
            (g66_train.BASE / arm / "train.jsonl").read_text().splitlines()[:PRE],
        )
    )
    rows = prefix + rows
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
            or r["reward"] != ("W" if arm == "win" else "J/2" if i < PRE else "(J+W)/2")
            or r["used_drafts"] != total["draft"]
            or r["auxiliary"] != total["combat"]
            or r["sweeps"] != total["draft"] + total["combat"]
            or r["options"] != total["draft_options"] + total["combat_options"]
            or abs(
                r["winning_options"]
                - (0 if i < PRE and arm != "win" else total["fork_wins"])
            )
            > 1e-6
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
    m["fine_by_kind"] = {}
    for r in rows[PRE:]:
        for key, c in r["cells"].items():
            m["fine_by_kind"].setdefault(key, Counter()).update(c)
    m["fine_credit"] = sum((Counter(r["credit"]) for r in rows[PRE:]), Counter())
    if m["fine_credit"]["draft_win_varies"] + m["fine_credit"][
        "combat_win_varies"
    ] != sum(x["fork_different"] for x in m["fine_by_kind"].values()):
        raise ValueError("inconsistent fork counts")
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
            anchor_mean=sum(x.get("anchor", 0.0) for x in part) / len(part),
            raw_win_pairs=sum(len(r["signals"]) for r in part),
            draft_excess=sum(r.get("draft_excess", 0) for r in part),
            combat_excess=sum(r.get("combat_excess", 0) for r in part),
            raw_wins=sum(c["wins"] for r in part for c in r["cells"].values()),
            effective_branch_wins=sum(
                c["fork_wins"] for r in part for c in r["cells"].values()
            ),
        )
    pre = [r for r in rows if r["step"] <= PRE]
    if k != "win" and any(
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
        or not all(181100000 <= s < 181701000 for s in TEST)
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

    plan = schedule()
    training = {k: training_record(k, plan) for k in KEYS}

    def result(tag):
        p = Path("results/graph70-" + tag + ".json")
        return json.loads(p.read_text()), digest(p)

    audit, verified = result("audit")
    if set(TEST).intersection(s for batch in plan for _, s, *_ in batch):
        raise ValueError("training leakage")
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

    if audit["panel"] != digest(Path("runs/g62/hold/complete.json")):
        raise ValueError("wrong panel")
    for k in ("base", *training):
        t = digest(folder(ARMS[k]) / "scratch.pt")
        source = (
            training[k]["tensors"][str(STEPS)]
            if k != "base"
            else training["full"]["tensors"]["64"]
        )
        if t != source:
            raise ValueError("wrong checkpoint")
    for k in ARMS:
        if audit["parity"][k]["actor"] != stamp(k):
            raise ValueError("sampler drift")
    for k in ("single",):
        if any(
            training[k][field] != training["full"][field]
            for field in ("parent", "adam")
        ):
            raise ValueError("different origins")
    report = {
        "repeats": result("repeats")[1],
        "pilot": result("pilot")[1],
        "curriculum": result("training")[1],
        "source": digest(Path(__file__)),
        "second": {
            k: {h: losses(rs) for h, rs in by.items()} for k, by in data.items()
        },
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
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": verified,
        "training": training,
        "panel": result("panel")[1],
    }
    Path("results/graph70.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
