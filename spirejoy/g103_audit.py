"""Check the exact sampled log probabilities, including the temperature switch."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

import g91_audit as ref
import g94_audit as prev
from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g76_train import read_net
from g89_audit import panel, sample
from g97_play import PARENT
from g98_audit import repaired
from g98_play import navdir
from g98_train import verify_counts
from g103_play import ARMS, COLD, KEYS, NEW, SWAPS, folder, settings, stamp
from v8_collect import digest


def corrected(k):
    return ARMS[k].arm in (*NEW, "fixed", "control")


def actor(k, step=None):
    cfg = ARMS["joy64" if k == "base" else k]
    if step not in (None, 128, 152):
        raise ValueError(step)
    net = read_net(PARENT / "step128" if step == 128 else folder(cfg))
    net.edges.mul_(cfg.graph)
    return net


def validate(k):
    groups = defaultdict(list)
    copies = Counter()
    routed = {9, 15} if corrected(k) else set()
    for h in HEROES:
        for s in range(254000000, 254000006):
            for typ, r in sample(k, h, s, settings):
                copies.update(verify_counts(r, corrected(k)))
                groups["nav" if r["dtype"] in routed else typ].append(r)
    if set(groups) != {"draft", "combat", "other"} | ({"nav"} if routed else set()):
        raise ValueError((k, groups.keys()))
    net = actor(k)
    result = {}
    for tag, rows in groups.items():
        if tag == "nav":
            result[tag] = check(read_net(navdir("fixed")), rows)
        else:
            t = 0.30 if k in COLD and tag == "combat" else 1.0
            other = actor(SWAPS[k][1]) if k in SWAPS and tag == "combat" else net
            result[tag] = check(
                lambda b, e, temp=t, n=other: policy(n, b, e, "split")[0] / temp, rows
            )
    return {"actor": stamp(k), "groups": result, "copies": copies}


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            f: digest(Path(f))
            for f in (
                "g98_audit.py",
                "g94_audit.py",
                "g91_audit.py",
                "g89_audit.py",
                "results/graph89-panel.json",
                "g81_gate.py",
                "g69_policy.py",
            )
        },
        "parity": {k: validate(k) for k in ARMS},
        "heroes": {},
    }
    with (
        patch.multiple(ref, actor=actor, KEYS=(*KEYS, "joy64", "win64")),
        patch.object(prev, "actor", actor),
    ):
        for h in HEROES:
            rows = panel(h)
            fixed = [(m, repaired(r)) for m, r in rows]
            draft = ref.draft(rows)
            draft["actors"].update(
                {
                    k: v
                    for k, v in ref.draft(fixed)["actors"].items()
                    if k != "base" and corrected(k)
                }
            )
            if draft["actors"].pop("base") != draft["actors"]["joy64"]:
                raise ValueError("different pre-training checkpoints")
            out["heroes"][h] = {
                "draft": draft,
                "tracking": {
                    k: prev.tracking(fixed, k, steps=(128, 152))
                    for k in ("control", *NEW)
                },
                "continuation_both_repaired": prev.continuation(fixed),
            }
    Path("results/graph103-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
