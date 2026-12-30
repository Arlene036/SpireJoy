"""Validate the actual routed sampler, and test unassisted graph alignment."""

from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as ref
import g94_audit as prev
import g98_stages as stages
from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g76_train import read_net
from g89_audit import panel, sample
from g97_play import CONTROLS, PARENT
from g98_play import ARMS, KEYS, NAV, NEW, corrected, folder, navdir, settings, stamp
from g98_train import verify_counts
from v8_collect import digest


def actor(k, step=None):
    if k in stages.ARMS:
        return read_net(stages.PATHS[k])
    if k == "base":
        return read_net(CONTROLS["base"] / "step64")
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
    copies = Counter()
    source = stages if k in stages.ARMS else None
    name = k if source else ARMS[k].arm
    routed = set(map(int, NAV[name][1].split(","))) if name in NAV else set()
    for h in HEROES:
        for s in range(240100000, 240100010):
            for typ, r in sample(k, h, s, source.settings if source else settings):
                copies.update(verify_counts(r, corrected(k)))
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
    return {
        "actor": source.stamp(k) if source else stamp(k),
        "groups": result,
        "copies": copies,
    }


def repaired(r):
    out = dict(r, cont=r["cont"].copy())
    ids = {
        v: w
        for i, v, w in zip(r["pool_tok"], r["pool_vid"], r["pool_w"], strict=True)
        if r["sec"][i] == 27
    }
    for j, kind in zip(r["cls_tok"], r["cls_kind"], strict=True):
        v = int(r["cat"][j, 17])
        if kind == 17 and r["sec"][j] == 32 and v > 11:
            out["cont"][j, 169] = np.float16(float(ids.get(v, 0)) / 5)
    verify_counts(out, True)
    return out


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
        "parity": {k: validate(k) for k in (*ARMS, *stages.ARMS)},
        "heroes": {},
    }
    with (
        patch.multiple(ref, actor=actor, KEYS=(*KEYS, *stages.ARMS)),
        patch.object(prev, "actor", actor),
    ):
        for h in HEROES:
            rows = panel(h)
            fixed = [(m, repaired(r)) for m, r in rows]
            draft = ref.draft(rows)
            draft["actors"].update(
                {k: v for k, v in ref.draft(fixed)["actors"].items() if corrected(k)}
            )
            if draft["actors"].pop("base") != draft["actors"]["joy64"]:
                raise ValueError("stage mismatch")
            out["heroes"][h] = {
                "draft": draft,
                "tracking": {
                    k: prev.tracking(
                        fixed if corrected(k) else rows, k, steps=(128, 152)
                    )
                    for k in NEW
                },
                "continuation_both_repaired": prev.continuation(fixed),
            }
    Path("results/graph98-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
