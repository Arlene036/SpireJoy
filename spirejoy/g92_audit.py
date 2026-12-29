"""Separate transfer to play rankings from play mass, validate every sampler path."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as reference
import g91_gap
import g91_stress
from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g81_gate import predict
from g83_train import read_net
from g88_ablate import zero_head
from g89_audit import panel, sample
from g89_stop import late
from g91_retain import REFERENCE, snapshots
from g92_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest

PROBE = range(226100000, 226100006)


def actor(k, step=None):
    cfg = ARMS[k]
    n = read_net(folder(cfg) if step is None else home(cfg.arm) / f"step{step}")
    n.mode = cfg.mode
    n.edges.mul_(cfg.graph)
    return zero_head(n) if k == "search" else n


def split(raw, assisted, play, mode):
    if mode not in ("rank", "family"):
        raise ValueError(mode)

    def mass(z):
        return torch.logsumexp(z.masked_fill(~play, -1e7), dim=1, keepdim=True)

    shift = mass(assisted) - mass(raw)
    if mode == "rank":
        return torch.where(play, assisted - shift, raw)
    return torch.where(play, raw + shift, assisted)


def distribution(net, b, edge, k):
    z, raw = policy(net, b, edge, "split")
    if b.is_combat.all() and k in ("rank", "family"):
        return split(raw, z, (b.cls_kind == 1) | (b.cls_kind == 2), k)
    return z


def validate(k):
    net = actor(k)
    groups = {t: [] for t in ("combat", "draft", "other")}
    for h in HEROES:
        for s in PROBE:
            for t, r in sample(k, h, s, settings):
                groups[t].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: distribution(net, b, e, k), rs)
            for t, rs in groups.items()
        },
    }


def setup():
    out = {}
    for key, ms in snapshots().items():
        evidence = out[key] = {"n": len(ms), "runs": len({s for s, _ in ms})}
        for mode in ("raw", "prior_long"):
            for _, r in ms:
                r["edge"] = np.zeros((r["n_classes"], 10), np.float32)
                if mode != "raw":
                    r["edge"][:, 0] = r[mode]
            for k in KEYS:
                p = predict(actor(k), ms)
                values = [
                    float(v[r["hit"]].sum()) for v, (_, r) in zip(p, ms, strict=True)
                ]
                evidence.setdefault(k, {})[mode] = {
                    "mass": sum(values) / len(values),
                    "top": sum(
                        int(r["hit"][v.argmax()])
                        for v, (_, r) in zip(p, ms, strict=True)
                    ),
                }
        old = json.loads(Path("results/graph91-retain.json").read_text())["cards"][key][
            "shared"
        ]
        if any(
            abs(evidence["shared"][t]["mass"] - old[t]["mass"]) > 1e-6
            for t in ("raw", "prior_long")
        ):
            raise ValueError("different reference menus")
    return out


def menu(h):
    panels = panel(h)
    with patch.multiple(reference, actor=actor, KEYS=KEYS):
        d = reference.draft(panels)
        c = reference.combat(reference.load_hands(h))

    def current(k):
        return actor("practice" if k == "prior" else "shared" if k == "shared" else k)

    with patch.object(g91_gap, "actor", current):
        gap = {"common": g91_gap.analyze(panels), "late": g91_gap.analyze(late(h))}
        for part in gap.values():
            part["actors"]["practice"] = part["actors"].pop("prior")
    with patch.multiple(
        g91_stress,
        actor=current,
        KEYS=KEYS,
        CHECKS=range(226300000, 226300016),
        sample=lambda k, h, s: sample("practice", h, s, settings),
    ):
        moves = g91_stress.probe(h)
    return {"draft": d, "combat": c, "actions": moves, "gap": gap}


def main():
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            str(f): digest(f)
            for f in [
                Path("g91_audit.py"),
                Path("g91_gap.py"),
                Path("g91_stress.py"),
                REFERENCE,
                reference.PANEL_FILE,
                reference.PANEL,
            ]
        },
        "parity": {k: validate(k) for k in ARMS},
        "setup": setup(),
        "heroes": {h: menu(h) for h in HEROES},
    }
    Path("results/graph92-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]:
        for k in sys.argv[1:]:
            print(k, validate(k)["groups"], flush=True)
    else:
        main()
