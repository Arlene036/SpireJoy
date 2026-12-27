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
from g75_report import direct_credit, use
from g77_eval import file, read
from g77_picks import PAIRS as CONTRASTS
from g77_play import ARMS, KEYS, PRE, STEPS, TEST, home
from g77_runtime import stamp
from g77_train import SAVES, birth, curriculum, info, source_arm
from v8_collect import digest


def rows(k):
    return list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))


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
        total = sum(map(Counter, r["cells"].values()), Counter())
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or (i in SAVES and r["source"] != m["weights"][str(i)])
            or r["source"]["edges"] != m["weights"]["0"]["edges"]
            or total["pairs"] != 16
            or total["resets"] != 2 * sum(bool(v[3]) for v in plan[i])
            or r["reward"]
            != ("W" if source_arm(k) == "win" else "J/2" if pre else "(J+W)/2")
            or not (r["used_drafts"] == total["draft"] == len(r["outcomes"]))
            or r["sweeps"] != total["draft"] + total["combat"]
            or r["options"] != total["draft_options"] + total["combat_options"]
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
                )
            }
        )
        t.update(
            raw_wins=total["wins"],
            different=total["different"],
            fork_wins=total["fork_wins"],
            combat_changes=r["credit"].get("combat_win_varies", 0),
        )
        varies = 0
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
            varies += change
            signals = (
                {}
                if pre
                else direct_credit(
                    a["scores"], v, "win" if source_arm(k) == "win" else "full"
                )
            )
            for z in (counters, t):
                z.update(signals)
                z.update(
                    draft_wins=int(w.sum()),
                    draft_changes=change,
                    draft_rollouts=w.size,
                    menus=1,
                )
        if varies != r["credit"].get("draft_win_varies", 0):
            raise ValueError((k, i, "win disagreement"))
    for label, starts in unique.items():
        by[label]["openings"] = len(starts)
    m["source"] = {
        str(Path(t).relative_to(Path.cwd())) if Path(t).is_absolute() else t: v
        for t, v in m["source"].items()
    }
    aux = Counter()
    for r in records[PRE:]:
        z = r["boss76"]
        if (
            z["enabled"] != (k in ("bare", "free"))
            or z["pairs"] != 4
            or z["forks"] != 4
        ):
            raise ValueError("incorrect local attribution")
        aux.update(z)
    m["combat_aux"] = aux
    if k in ("full", "light"):
        from g77_policy import WEIGHT

        strict = rows("strict")[PRE]
        if any(
            records[PRE][t] != strict[t]
            for t in ("source", "outcomes", "cells", "signals")
        ):
            raise ValueError("different initial trajectories")
        distill = [r["distill"] for r in records[PRE:]]
        if not all(
            z["weight"] == WEIGHT[k] and z["count"] > 0 and np.isfinite(z["divergence"])
            for z in distill
        ):
            raise ValueError("bad distillation log")
        m["search"] = distill
    m.update(phases=phases, breakdown=by, maxerr=max(r["maxerr"] for r in records))
    return m


def result(tag):
    p = Path("results/graph77-" + tag + ".json")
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
    audit, verified = result("audit")
    if audit["panel"] != result("panel")[1] or any(
        audit["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("different actors")
    usage = {
        k: {"records": digest(file(k)), "heroes": {h: use(rs) for h, rs in by.items()}}
        for k, by in data.items()
    }
    Path("results/graph77-usage.json").write_text(encode(usage) + "\n")
    choices = {
        "source": digest(file("full")),
        "audit": verified,
        "panel": audit["panel"],
        "heroes": {
            h: {"fixed": r["fixed"], "gap": r["gap"]}
            for h, r in audit["heroes"].items()
        },
    }
    Path("results/graph77-choices.json").write_text(encode(choices) + "\n")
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
        "exam": result("exam")[1],
        "training": training,
        "panel": result("panel")[1],
    }
    Path("results/graph77.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
