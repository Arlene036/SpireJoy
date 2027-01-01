"""Assemble pairs and replay exact policy inputs. Do not expose future information."""

from collections import Counter
from math import sqrt
from statistics import fmean

import numpy as np

from g26_eval import HEROES
from g56_policy import offset
from g125_collect import REPS, SEEDS, trace, verified
from joyrm.sequence125 import contrasts, evaluate
from v9_data import decode


def compile_data():
    stats = {h: Counter() for h in HEROES}
    raw = {}
    scores = {}
    for job, x in verified():
        hero = job[0]
        group = stats[hero]
        group.update(runs=1, caps=int(x["cap"] is not None))
        if x["cap"] is not None:
            raise ValueError("censored group")
        scores[job] = evaluate(x["events"], x["won"])
        score = scores[job]
        group.update(
            passed1=int(score["progress"][1] >= 1),
            passed2=int(score["progress"][1] >= 2),
            won=int(x["won"]),
        )
        raw[job] = {k: x[k] for k in ("combat", "draft", "prefix")}
    output = {}
    for h in HEROES:
        groups = {}
        for s in SEEDS:
            keys = [(h, s, i) for i in range(REPS)]
            labels = contrasts([scores[k] for k in keys])
            stats[h].update(
                groups=1,
                same_tier=sum(t >= 2 for _, _, t in labels),
                progress_diff=int(any(abs(v) > 1e-10 for v, _, _ in labels)),
                joy_diff=int(any(abs(q) > 1e-10 for _, q, _ in labels)),
            )
            groups.update(zip(keys, labels, strict=True))
        a = np.array([v[:2] for v in groups.values()])
        rms = np.sqrt(np.mean(a * a, axis=0))
        if (rms < 1e-9).any() or abs(a[:, 0] @ a[:, 1]) > 1e-9:
            raise ValueError("degenerate or correlated rewards")
        stats[h].update(
            s_rms=float(rms[0]),
            t_rms=float(rms[1]),
            projection=float(a[:, 0] @ a[:, 1]),
            **{k: fmean(scores[job][k] for job in groups) for k in ("S", "T", "J")},
        )
        for k, (s, t, _) in groups.items():
            output[k] = (float(s / rms[0]), float((s / rms[0] + t / rms[1]) / sqrt(2)))
    return raw, output, stats


def items(job, meta):
    probes = {j: vals for j, _, vals in meta["combat"]}
    drafts = dict(meta["draft"])
    for row in decode(trace(job)):
        j = row["index"]
        if [row["dtype"], row["a"], row["n_classes"]] != meta["prefix"][j]:
            raise ValueError("recorded action mismatch")
        if row["n_classes"] < 2 or row["dtype"] in (9, 15):
            continue
        if row["is_combat"]:
            edges = np.zeros((row["n_classes"], 10), np.float32)
            edges[:, 0] = offset(probes.pop(j))
            row["edge"] = edges
            tag = "combat"
        elif row["dtype"] == 10:
            row["edge"] = np.asarray(drafts[j], np.float32)
            tag = "draft"
        else:
            tag = "other"
        yield tag, row
    if probes:
        raise ValueError("lost combat decisions")
