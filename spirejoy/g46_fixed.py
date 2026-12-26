"""Held-out action transfer, explicit graph channel and Rust inference consistency."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g44_fixed import predict
from g45_finish import probe
from g45_fixed import infer
from g45_train import bias, dataset
from g46_diagnose import preference
from g46_play import ARMS, HEADS, actor, collect
from g46_train import paired
from v9_data import decode

DRAFTS = ("original", "swap", "blind", "blend", "win")


def corrected(rows, key):
    return infer(rows, HEADS[key].resolve())


def zero(row):
    return {
        **row,
        "baseline": row["baseline"] - bias(row),
        "edge": np.zeros_like(row["edge"]),
    }


def compare(rows, action):
    z = corrected(rows, action)
    old = corrected(rows, "original")
    off = corrected([zero(r) for r in rows], action)
    confirm = defaultdict(list)
    changed = 0
    zero_flip = 0
    repeat_skip = 0
    always = 0
    for r, l, prev, blank in zip(rows, z, old, off, strict=True):
        p = prob(l)
        diff = p - prob(prev)
        changed += int(prev.argmax() != l.argmax())
        zero_flip += int(blank.argmax() != l.argmax())
        confirm["tv"].append(np.abs(diff).sum() / 2)
        g = bias(r)
        if np.ptp(g) > 1e-6:
            confirm["graph_prior"].append((prob(blank + g) - prob(blank)) @ g)
            confirm["graph_response"].append((p - prob(blank + g)) @ g)
            confirm["graph_net"].append((p - prob(blank)) @ g)
        for k in ("new", "old"):
            q = preference(r, k, True)
            confirm[k + "_utility"].append(diff @ q.mean(0))
            confirm[k + "_joy"].append(diff @ r[k][4:, :, 1].mean(0))
        confirm["interaction"].append(
            confirm["new_utility"][-1] - confirm["old_utility"][-1]
        )
        skip = r["cls_kind"] == 18
        if skip.any() and (~skip).any():
            confirm["skip"].append(p[skip].sum())
            q = preference(r, "new")
            if (q[:, skip] > q[:, ~skip] + 1e-9).all():
                confirm["strict_skip"].append(p[skip].sum())
                always += int(skip[l.argmax()])
                q2 = preference(r, "new", True).mean(0)
                repeat_skip += int((q2[skip] > q2[~skip] + 1e-9).all())
    return {
        "n": len(rows),
        "top": changed,
        "zero_top": zero_flip,
        "eligible": len(confirm["skip"]),
        "strict": len(confirm.get("strict_skip", [])),
        "repeated": repeat_skip,
        "ranked_first": always,
        "effects": {k: interval(v) for k, v in confirm.items()},
    }


def check(key):
    by = defaultdict(list)
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            for i in range(3):
                trace = Path(tmp) / "trace"
                out = collect(key, h, 136012000 + i, 41, save=trace)
                if out != collect(key, h, 136012000 + i, 41):
                    raise ValueError("tracing changed decisions")
                _, g, _ = out
                edges = {x[0]: x[4] for x in g["kg"]}
                rows = list(decode(trace))
                if len(rows) != g["end"]:
                    raise ValueError("incomplete trace")
                for row in rows:
                    if row["dtype"] == 10:
                        row["edge"] = edges[row["index"]]
                    index = (
                        (3 if row["dtype"] == 2 else 2)
                        if row["is_combat"]
                        else int(row["dtype"] == 10)
                    )
                    by[index].append(row)
    out = {}
    _, t, d = ARMS[key]
    for i, part in by.items():
        scores = predict(part, actor(key)[i] or actor(key)[2])
        for r, v in zip(part, scores, strict=True):
            r["baseline"] = v.astype(np.float32)
        tag = {1: d, 2: t}.get(i)
        if tag:
            scores = corrected(part, tag)
        err = max(
            float(np.max(np.abs(v - r["logits"])))
            for r, v in zip(part, scores, strict=True)
        )
        if err > 5e-4:
            raise ValueError((key, i, err))
        out[str(i)] = {"n": len(part), "error": err}
    return out


def main():
    torch.set_num_threads(1)
    draft, _ = paired("panel")
    turn, _ = dataset("panel", "turn")
    results = {}
    for h in HEROES:
        rows = [r for r in draft if r["hero"] == h]
        fights = [r for r in turn if r["hero"] == h]
        results[h] = {k: compare(rows, k) for k in DRAFTS}
        results[h]["combat"] = {
            k: probe(fights, corrected(fights, k)) for k in ("tactical", "finish")
        }
    results["checked"] = {
        k: check(k)
        for k in (
            "newOld46",
            "control46",
            "paired46",
            "finish46",
            "blend46",
            "blind46",
            "off46",
        )
    }
    Path("results/graph46-fixed.json").write_text(encode(results) + "\n")


if __name__ == "__main__":
    main()
