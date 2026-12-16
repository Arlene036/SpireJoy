"""Held-state diagnosis of local feedback. Use labels for grouping only."""

import csv
from collections import defaultdict

import numpy as np
import torch

from effect_rules import rules_for
from v2_env import ROOT, load
from v2_signal import V, opt
from v2_train import restore, sample


def group(p, action):
    observed = []
    for _, sec, i, up, *_ in p["tokens"]:
        if sec not in (8, 29):
            continue
        for attrs, _ in rules_for(*V[i], up == 1):
            if attrs[2] in ("poison", "increase_poison"):
                observed.append(V[i][1])
    return bool(observed), observed


@torch.no_grad()
def diagnose(names):
    models = [restore(k) for k in names]
    result = []
    buckets = defaultdict(list)
    for f in sorted((ROOT / "dev_base").glob("Silent-*.gz")):
        d = load(f)
        for j, p in enumerate(d["path"]):
            if p["type"] != 10:
                continue
            for a in range(len(p["kinds"])):
                if V[opt(p, a)][1] != "NOXIOUS_FUMES_CARD":
                    continue
                supported, obs = group(p, a)
                x = sample(d, j)
                scores = [m(x)[0] for m in models]
                data = [int(p["teacher"] == a)]
                for s in scores:
                    data.extend([int(int(s.argmax()) == a), float(s.softmax(-1)[a])])
                buckets[supported].append(data)
                result.append(
                    [d["seed"], p["floor"], "|".join(obs) or "无已标注组件", *data]
                )
    file = ROOT / f"contexts-{names[-1]}.csv"
    with file.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["开发种子", "楼层", "已标注的相关牌或遗物", "原版首选"]
            + [k + t for k in names for t in ("首选", "概率")]
        )
        w.writerows(result)
    for k, v in buckets.items():
        print(k, len(v), np.round(np.mean(v, 0), 3), sum(row[2] > row[4] for row in v))


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    diagnose(sys.argv[1:])
