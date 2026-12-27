"""Validate the full history, paired starts, and independent panels before publishing."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS
from g46_report import stages
from g65_report import losses, reach
from g73_policy import pair_weights
from g73_report import aligned, timing
from g75_eval import file, read
from g75_picks import PAIRS as CONTRASTS
from g75_play import ARMS, BASE, KEYS, PRE, STEPS, TEST, stamp
from g75_train import SAVES, birth, curriculum, info
from v8_collect import digest


def rows(k):
    return list(map(json.loads, (BASE / k / "train.jsonl").read_text().splitlines()))


def direct_credit(scores, v, variant):
    """Logit-space reward derivative at old policy, before KL and backprop."""
    z = torch.as_tensor(scores, dtype=torch.float64)
    p = z.softmax(0)
    w, j = torch.as_tensor(v[:, :, :2], dtype=torch.float64).unbind(-1)

    def direction(y):
        q = y.mean(0)
        a = pair_weights(y, variant)[0]
        return p * (q - p @ q) + 0.25 * a

    grad = direction(w if variant == "win" else (j + w) / 2)
    no_win = direction(torch.zeros_like(w) if variant == "win" else j / 2)
    diff = float((grad - no_win).abs().sum())
    return {
        "w_sensitive": int(diff > 1e-10),
        "w_shift_l1": diff,
        "joint_l1": float(grad.abs().sum()),
    }


def training_record(k):
    m = info(k)
    plan = curriculum(k)
    with TemporaryDirectory() as d:
        net = birth(k)
        if net.export(Path(d)) != m["weights"]["0"]:
            raise ValueError("not the specified random initialization")
    m["parameters"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    records = rows(k)
    if k == "standard" and records[:PRE] != rows("full")[:PRE]:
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
            or r["reward"] != ("W" if k == "win" else "J/2" if pre else "(J+W)/2")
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
                else direct_credit(a["scores"], v, "win" if k == "win" else "full")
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
    m.update(phases=phases, breakdown=by, maxerr=max(r["maxerr"] for r in records))
    return m


def use(rs):
    out = {}
    for r in rs:
        for c, flags in r["usage"].items():
            if "picked" in flags:
                out.setdefault(c, Counter()).update(set(flags))
    return out


def result(tag):
    p = Path("results/graph75-" + tag + ".json")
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
    Path("results/graph75-usage.json").write_text(encode(usage) + "\n")
    choices = {
        "source": digest(file("full")),
        "audit": verified,
        "panel": audit["panel"],
        "heroes": {
            h: {"fixed": r["fixed"], "gap": r["gap"]}
            for h, r in audit["heroes"].items()
        },
    }
    Path("results/graph75-choices.json").write_text(encode(choices) + "\n")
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
        "training": training,
        "panel": result("panel")[1],
    }
    Path("results/graph75.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
