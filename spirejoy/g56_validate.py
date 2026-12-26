"""Cross-check sampled rollout logits including endpoints with zero PPO updates."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, STREAM, encode
from g52_train import soft
from g53_audit import infer
from g56_audit import read
from g56_cross import verify
from g56_policy import ARMS, MID, STEPS, path
from g56_train import collect
from v8_collect import digest

CHECKS = range(152700000, 152700006)


def check(model, rows):
    if not rows:
        raise ValueError("missing family")
    replay = infer(model, rows, "base")
    errors = []
    confidence = []
    entropy = []
    for row, z in zip(rows, replay, strict=True):
        v = row["logits"].astype(float)
        action = row["a"]
        p, q = soft(v), soft(z.astype(float))
        errors.append([max(abs(z - v)), abs(np.log(p[action]) - np.log(q[action]))])
        confidence.append(float(p.max() >= 0.995))
        entropy.append(-sum(p * np.log(p.clip(1e-16))))
    logit, prob = np.max(errors, 0)
    if not np.isfinite(errors).all() or max(logit, prob) > 5e-4:
        raise ValueError("sampled action drift")
    return {
        "n": len(rows),
        "error": logit,
        "log_prob_error": prob,
        "entropy": np.mean(entropy),
        "sharp": sum(confidence),
    }


def main():
    torch.set_num_threads(1)
    verify()
    report = {}
    for k, plan in ARMS.items():
        report[k] = {}
        for step in (0, MID, STEPS):
            folder = path(k, step)
            net = read(k, step)
            rows = [
                r
                for h in HEROES
                for s in CHECKS
                for r in collect((folder, h, s, STREAM, plan, None))[1]
            ]
            groups = {"combat": [], "draft": [], "other": []}
            for row in rows:
                label = (
                    "combat"
                    if row["is_combat"]
                    else "draft"
                    if row["dtype"] == 10
                    else "other"
                )
                groups[label].append(row)
            stats = {t: check(net, rows) for t, rows in groups.items()}
            report[k][step] = {"model": digest(folder / "scratch.pt"), "groups": stats}
            print(
                k,
                step,
                len(rows),
                max(x["log_prob_error"] for x in stats.values()),
                flush=True,
            )
    Path("results/graph56-validate.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
