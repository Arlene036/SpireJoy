"""A held-out panel separates planner agreement, estimated utility and graph effects."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g52_train import soft
from g53_audit import infer
from g56_audit import align, pair, transfer
from g56_policy import MID, STEPS
from g56_train import policy
from g57_audit import abstain, agreement
from g58_panel import PANEL, rows
from g58_play import info, path
from v8_collect import digest

ARMS = ("victory", "strict", "course", "full", "private", "rank", "combined", "flat")
ALIASES = {"victory": "win", "full": "shared", "combined": "full"}


def read(arm, step):
    model = policy()
    model.load_state_dict(torch.load(path(arm, step) / "scratch.pt", weights_only=True))
    return model.eval()


def audit(data, models):
    cb = data[0]["is_combat"]
    bare = {
        k: [z.astype(float) for z in infer(net, data, "off")]
        for k, net in models.items()
    }
    signal = (
        [x["bonus"].astype(float) for x in data]
        if cb
        else [
            a - b
            for a, b in zip(
                infer(models["pre"], data, "base"), bare["pre"], strict=True
            )
        ]
    )
    scores = {
        k: [a + b for a, b in zip(z, signal, strict=True)] for k, z in bare.items()
    }
    err = max(
        abs(z - r["logits"]).max() for z, r in zip(scores["pre"], data, strict=True)
    )
    if err > 5e-4:
        raise ValueError(("policy mismatch", err))
    pairs = [
        ("full", "flat"),
        ("full", "rank"),
        ("private", "course"),
        ("private", "shared"),
        ("full", "shared"),
        ("flat", "private"),
        ("rank", "course"),
        ("full", "strict"),
        ("full", "course"),
        ("full", "pre"),
        ("full", "private"),
        ("private", "strict"),
        ("course", "strict"),
        ("strict", "win"),
        ("full", "win"),
    ]
    change = {}
    for k in models:
        scores[k + "_bare"] = bare[k]
        pairs.append((k, k + "_bare"))
        delta = [a - b for a, b in zip(bare[k], bare["pre"], strict=True)]
        change[k] = {"all": align(data, signal, delta, False)}
        if cb:
            change[k].update(
                teacher=agreement(data, signal, bare[k]),
                within_play=agreement(data, signal, bare[k], True),
            )
        else:
            change[k]["cards"] = align(data, signal, delta, True)
    pairs.extend(
        [
            ("full_bare", "course_bare"),
            ("full_bare", "flat_bare"),
            ("private_bare", "shared_bare"),
            ("private_bare", "course_bare"),
            ("private_bare", "strict_bare"),
            ("full_bare", "strict_bare"),
        ]
    )
    if cb:
        # One-step interventions only, scored on the identical continuation table.
        scores["planner"] = signal
        for key in models:
            scores[key + "_soft"] = [
                q + 0.25 * b for q, b in zip(signal, bare[key], strict=True)
            ]
            pairs.extend([(key, key + "_soft"), (key, "planner")])
    if not cb:
        for key in ("gain", "rotate"):
            scores[key] = [z.astype(float) for z in infer(models["full"], data, key)]
            pairs.append((key, "full"))
    if not cb:
        scores["uniform"] = [np.zeros_like(z) for z in signal]
        for key in models:
            pairs.append((key, "uniform"))
    stats = {}
    for k, z in scores.items():
        p = [soft(x) for x in z]
        stats[k] = {
            "entropy": np.mean([-(v * np.log(v.clip(1e-15))).sum() for v in p]),
            "extreme": sum(float(v.max() >= 0.995) for v in p),
        }
        if not cb:
            stats[k]["skip"] = np.mean(
                [v[r["cls_kind"] == 18].sum() for r, v in zip(data, p, strict=True)]
            )
    repeat = {}
    if not cb:
        # Would two disjoint continuations agree on a skip advantage over the mean card?
        d = np.array(
            [
                r["returns"][:, r["cls_kind"] == 18, 1].mean(1)
                - r["returns"][:, r["cls_kind"] == 17, 1].mean(1)
                for r in data
                if 18 in r["cls_kind"] and 17 in r["cls_kind"]
            ]
        )
        both = (abs(d) > 1e-7).all(1)
        repeat = {
            "n": len(d),
            "non_ties": int(both.sum()),
            "same_sign": int((d.prod(1)[both] > 0).sum()),
            "skip_advantage": ci(d.mean(1)),
        }
    return {
        "repeat": repeat,
        "n": len(data),
        "actions": sum(r["n_classes"] for r in data),
        "trajectories": sum(r["returns"].shape[0] * r["n_classes"] for r in data),
        "wins": int(sum(r["returns"][:, :, 0].sum() for r in data)),
        "error": float(err),
        "alignment": change,
        "policies": stats,
        "transfer": transfer(data),
        "skip_vs_take": None if cb else abstain(data, scores["full"]),
        "paired": {a + "-" + b: pair(data, scores[a], scores[b]) for a, b in pairs},
    }


def main():
    torch.set_num_threads(1)
    meta = {k: info(k) for k in ARMS}
    models = {ALIASES.get(a, a): read(a, STEPS) for a in ARMS}
    models["pre"] = read("strict", MID)
    panel = PANEL / "complete.json"
    data = list(rows())
    files = json.loads(panel.read_text())["files"]
    report = {
        "panel": digest(panel),
        "exclusions": Counter(x for x in files if x in ("cap", "none")),
        "weights": {k: v["tensors"] for k, v in meta.items()},
    }
    for h in HEROES:
        report[h] = {}
        for kind in ("combat", "draft"):
            a = audit([r for r in data if r["hero"] == h and r["kind"] == kind], models)
            report[h][kind] = a
            print(h, kind, a["n"], a["error"], flush=True)
    Path("results/graph58-audit.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
