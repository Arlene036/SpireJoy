"""Cross-check sampled rollout logits including endpoints with zero PPO updates."""

from pathlib import Path

import torch

from g26_eval import HEROES, STREAM, encode
from g56_train import collect
from g57_validate import check
from g58_audit import read
from g58_play import info
from g58_policy import ARMS, path
from v8_collect import digest

CHECKS = range(156700000, 156700006)


def main():
    torch.set_num_threads(1)
    report = {}
    for k in ARMS:
        report[k] = {}
        for step in map(int, info(k)["tensors"]):
            folder = path(k, step)
            net = read(k, step)
            rows = [
                r
                for h in HEROES
                for s in CHECKS
                for r in collect((folder, h, s, STREAM, "guard", None))[1]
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
    Path("results/graph58-validate.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
