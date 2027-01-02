"""Measure how often longer outcomes can change the fitted training targets."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import g143_train as fit
from g26_eval import encode
from g139_train import rotations
from v8_collect import digest


def pair_counts(t, blocks):
    # Report distinct actions, never attribute a preference to the name of a card.
    q = t["full"].mean(0)
    order = t["ordered"]
    now = np.mean(
        [x["clear"] * (0.7 + 0.3 * x["quality"]) for x in blocks], axis=(0, 1)
    )
    passed = np.mean([x["passed"] for x in blocks], axis=(0, 1))
    winner = np.mean([x["win"] for x in blocks], axis=(0, 1))
    picks = {int(a) for a, b in order if now[a] + 1e-8 < now[b]}
    cross = {
        int(a) for a, b in order if now[a] + 1e-8 < now[b] and passed[a] > passed[b]
    }
    rare = {int(a) for a, b in order if t["p"][a] < 0.01}
    return Counter(
        menus=1,
        has_win=int(winner.max() > 0),
        win_gap=int(np.ptp(winner) > 0),
        pass_gap=int(np.ptp(passed) > 0),
        q_gap=int(np.ptp(q) > 0.05),
        ranked=int(len(order) > 0),
        later=int(bool(picks)),
        later_pass=int(bool(cross)),
        rare=int(bool(rare)),
    )


def run():
    torch.set_num_threads(1)
    src = json.loads(fit.OUT.read_text())
    if src["inputs"] != fit.origin():
        raise ValueError("origin")
    data, _ = fit.towers.base.load(
        "train", fit.towers.read_net(fit.towers.START).requires_grad_(False)
    )
    more = fit.parent.additional()
    support = Counter()
    groups = defaultdict(Counter)
    for t in data:
        blocks = [t]
        if t["family"] == "draft":
            blocks.append(more[(t["hero"], t["opening"], t["tag"], t["index"])])
        fit.assign(t, more, support)
        groups[t["hero"] + "/" + t["family"]].update(pair_counts(t, blocks))
    scale = fit.towers.base.scales(data)
    if (
        more
        or support != src["pair_support"]
        or scale != src["scale"]
        or fit.towers.base.label(data, scale) != src["intervention"]
    ):
        raise ValueError("different data")
    for t in data:
        group = groups[t["hero"] + "/" + t["family"]]
        p = t["p"]
        target = t["targets"]["full"].double().numpy()
        rare = p < 0.01
        group.update(
            top=int(target.argmax() != p.argmax()),
            rare_up=int(np.any(rare & (target - p > 0.01))),
            tv=float(0.5 * abs(target - p).sum()),
        )
        if t["family"] == "draft":
            cards = t["case"][2].eq(17).numpy()
            if cards.sum() > 1 and p[cards].sum() > 0:
                _, _, alpha = rotations(t["full"], p, cards, scale["full"]["draft"])
                group["multi"] += 1
                group["shrunk"] += int(alpha < 0.01)
                group["card_top"] += int(target[cards].argmax() != p[cards].argmax())
    new = Path("results/graph144-training.json")
    targets = json.loads(new.read_text())["targets"]
    for k, c in groups.items():
        if c["top"] != targets[k]["old_top"] or c["menus"] != targets[k]["menus"]:
            raise ValueError("label mismatch")
    files = [
        new,
        fit.OUT,
        "g144_support.py",
        "g143_train.py",
        "g140_train.py",
        "g139_train.py",
        "g134_target.py",
        "g129_objective.py",
    ]
    out = {"groups": dict(groups), "source": {str(k): digest(Path(k)) for k in files}}
    Path("results/graph144-support.json").write_text(encode(out) + "\n")
    print(dict(groups))


if __name__ == "__main__":
    run()
