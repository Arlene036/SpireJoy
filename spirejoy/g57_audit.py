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
from g55_bank import FIELDS
from g56_audit import align, pair, transfer
from g56_policy import MID, STEPS
from g56_train import policy
from g57_panel import PANEL, rows
from g57_play import info
from g57_policy import ARMS, path
from v8_collect import digest


def read(arm, step):
    model = policy()
    model.load_state_dict(torch.load(path(arm, step) / "scratch.pt", weights_only=True))
    return model.eval()


def agreement(data, signal, logits, only_play=False):
    values = []
    for r, q, z in zip(data, signal, logits, strict=True):
        if only_play:
            mask = np.isin(r["cls_kind"], [1, 2])
            q, z = q[mask], z[mask]
        if len(q) < 2 or np.ptp(q) < 1e-6:
            continue
        target = soft(1.5 * q)
        approx = soft(z)
        gap = q.max() - q
        values.append(
            [
                float(gap[z.argmax()] < 1e-6),
                approx @ gap,
                (np.log(target) - np.log(approx.clip(1e-30))) @ target,
            ]
        )
    return {
        "n": len(values),
        **(
            {
                k: ci(a)
                for k, a in zip(
                    ("agree", "regret", "kl"), np.asarray(values).T, strict=True
                )
            }
            if values
            else {}
        ),
    }


def abstain(data, logits):
    out = []
    for r, z in zip(data, logits, strict=True):
        card = r["cls_kind"] == 17
        skip = r["cls_kind"] == 18
        if skip.sum() == 1 and card.any() and (card | skip).all():
            q = r["returns"].mean(0)
            out.append(q[skip][0] - soft(z[card]) @ q[card])
    a = np.array(out)
    return {
        "n": len(a),
        "gap": {k: ci(x) for k, x in zip(FIELDS, a.T, strict=True)},
        "better_joy": int((a[:, 1] > 1e-7).sum()),
        "worse_joy": int((a[:, 1] < -1e-7).sum()),
    }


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
        ("full", "strict"),
        ("full", "course"),
        ("full", "pre"),
        ("full", "distill"),
        ("distill", "strict"),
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
            ("distill_bare", "strict_bare"),
            ("full_bare", "strict_bare"),
        ]
    )
    if cb:
        # One-step interventions only, scored on the identical continuation table.
        scores["planner"] = signal
        for key in ("strict", "course", "full", "distill"):
            scores[key + "_soft"] = [
                q + 0.25 * b for q, b in zip(signal, bare[key], strict=True)
            ]
            pairs.extend([(key, key + "_soft"), (key, "planner")])
    if not cb:
        for key in ("gain", "rotate"):
            scores[key] = [z.astype(float) for z in infer(models["full"], data, key)]
            pairs.append((key, "full"))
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
    return {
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
    models = {("win" if a == "victory" else a): read(a, STEPS) for a in ARMS}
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
    Path("results/graph57-audit.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
