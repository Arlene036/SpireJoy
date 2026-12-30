"""Validate the actual routed sampler, and test unassisted graph alignment."""

from collections import defaultdict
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
from g97_play import ARMS, KEYS, NAV, NEW, PARENT, folder, navdir, settings, stamp
from v8_collect import digest


def actor(k, step=None):
    cfg = ARMS[k]
    path = folder(cfg)
    if step in (64, 96, 128):
        path = PARENT / f"step{step}"
    elif step is not None and (step != 152 or k not in NEW):
        raise ValueError("unknown training checkpoint")
    net = read_net(path)
    net.edges.mul_(cfg.graph)
    return net


def validate(k):
    groups = defaultdict(list)
    name = ARMS[k].arm
    routed = set(map(int, NAV[name][1].split(","))) if name in NAV else set()
    for h in HEROES:
        for s in range(238100000, 238100010):
            for typ, r in sample(k, h, s, settings):
                groups["nav" if r["dtype"] in routed else typ].append(r)
    if set(groups) != {"draft", "combat", "other"} | ({"nav"} if routed else set()):
        raise ValueError((k, groups.keys()))
    net = actor(k)
    result = {}
    for tag, rows in groups.items():
        if tag == "nav":
            result[tag] = check(read_net(navdir(name)), rows)
        else:
            result[tag] = check(lambda b, e: policy(net, b, e, "split")[0], rows)
    return {"actor": stamp(k), "groups": result}


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            f: digest(Path(f))
            for f in (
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
        patch.multiple(ref, actor=actor, KEYS=KEYS),
        patch.object(prev, "actor", actor),
    ):
        for h in HEROES:
            rows = panel(h)
            out["heroes"][h] = {
                "draft": ref.draft(rows),
                "tracking": {k: prev.tracking(rows, k, steps=(128, 152)) for k in NEW},
                "continuation": prev.continuation(rows),
            }
    Path("results/graph97-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
