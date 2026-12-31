"""Exploratory replay-dose check. No hold decisions update the policy or select a model."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g118_bank import BASE, FIELDS, rows
from g118_train import PARENT, REPEAT, STEPS, Trainer, distribution, reward, teacher
from v8_collect import digest

OUT = Path("results/graph118-curve.json")
DOSES = (0, 1, 4, 8)


@torch.no_grad()
def score(net, items, arm, tau):
    # Aggregate by opening before computing the paired interval.
    payload = {}
    for start in range(0, len(items), 32):
        subset = items[start : start + 32]
        logp, mask, _, _ = distribution(net, subset)
        for lp, m, row in zip(logp, mask, subset, strict=True):
            p = lp[m].double().exp().numpy()
            p /= p.sum()
            base = row["ps"][1].astype(float)
            base /= base.sum()
            v = reward(row, arm)
            q = teacher(base, v, tau)
            gap = p - base
            outputs = row["results"].mean(0)
            group = f"{row['hero']}/{row['act118']}"
            payload.setdefault(group, []).append(
                {
                    "kl": float(q @ (np.log(q.clip(1e-35)) - np.log(p.clip(1e-35)))),
                    "shift": float(abs(gap).sum() / 2),
                    "target": float(gap @ v),
                    "stage": float(gap @ outputs[:, FIELDS.index("stage")]),
                    "J": float(gap @ outputs[:, FIELDS.index("J")]),
                }
            )
    total = [v for vs in payload.values() for v in vs]
    if len(payload) != 2 * len(HEROES) or len(total) != len(items):
        raise ValueError("incomplete assessment")
    payload["all"] = total
    return {
        group: {m: paired([r[m] for r in seq]) for m in seq[0]}
        for group, seq in payload.items()
    }


def binding():
    return {
        "source": digest(Path(__file__)),
        "train": digest(Path("g118_train.py")),
        "parent": digest(PARENT / "scratch.pt"),
        "ledgers": {k: digest(BASE / k / "complete.json") for k in ("train", "hold")},
        "checks": {
            k: digest(BASE / k / "step200/scratch.pt") for k in ("terminal", "upstream")
        },
        "step_counts": [i * STEPS * REPEAT for i in DOSES],
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hold = list(rows("hold"))
    result = binding()
    for arm in result["checks"]:
        t = Trainer(arm)
        if {r["opening"] for r in t.items} & {r["opening"] for r in hold}:
            raise ValueError("hold overlap")
        net = read_net(PARENT)
        result[arm] = {}
        for dose in range(max(DOSES) + 1):
            if dose:
                for i in range(REPEAT):
                    t.run(net, i)
            if dose == 1:
                known = read_net(BASE / arm / "step200").state_dict()
                if any(
                    not torch.equal(known[k], v) for k, v in net.state_dict().items()
                ):
                    raise ValueError("1x update differs from exported actor")
            if dose in DOSES:
                data = {
                    key: score(net, seq, arm, t.tau)
                    for key, seq in (("train", t.items), ("hold", hold))
                }
                result[arm][str(dose)] = data
                print(arm, dose, data["hold"]["all"]["target"], flush=True)
    OUT.write_text(encode(result) + "\n")


def verify():
    data = json.loads(OUT.read_text())
    for k, v in binding().items():
        if data[k] != v:
            raise ValueError("changed dose check")
    for arm in data["checks"]:
        if set(data[arm]) != set(map(str, DOSES)):
            raise ValueError("missing dose")
        for sample in ("train", "hold"):
            if abs(data[arm]["0"][sample]["all"]["shift"][0]) > 2e-5:
                raise ValueError("parent mismatch")


if __name__ == "__main__":
    main()
    verify()
