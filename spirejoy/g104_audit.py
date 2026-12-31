"""Check sampling, fixed offers and held-out combat across both factors."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as ref
import g94_audit as prev
import g103_audit as prior
import g103_probe as probe
from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g89_audit import panel
from g90_opportunities import prob
from g97_nav import probabilities
from g98_audit import repaired
from g101_intervention import replay
from g102_bank import INDEX, read
from g104_play import ARMS, CELLS, FACTORS, KEYS, LOW, folder, settings, stamp
from v8_collect import digest


def actor(k, step=None):
    if step not in (None, 128, 152):
        raise ValueError(step)
    cfg = ARMS["practice" if step == 128 or k == "base" else k]
    net = read_net(folder(cfg))
    net.edges.mul_(cfg.graph)
    return net


def combat(workers):
    rows = read()
    tasks = [
        (job, "fixed", 0)
        for job, _ in map(json.loads, INDEX.read_text().splitlines()[1:])
    ]
    with ThreadPoolExecutor(workers) as pool:
        offsets = list(pool.map(replay, tasks))
    out = {}
    for k in ("fixed", *CELLS):
        raw = probabilities(prior.actor("fixed") if k == "fixed" else actor(k), rows)
        out[k + "_net"] = raw
        out[k] = [
            prob(np.log(v.clip(1e-35)) + b) for v, b in zip(raw, offsets, strict=True)
        ]
    err = max(
        float(np.ptp(0.3 * r["logits"] - np.log(p.clip(1e-35))))
        for r, p in zip(rows, out["fixed"], strict=True)
    )
    if err > 5e-4:
        raise ValueError(("search offset mismatch", err))
    with patch.object(probe, "PAIRS", FACTORS + (("full", "control"),)):
        return {
            "index": digest(INDEX),
            "max_error": err,
            "groups": probe.summarize(rows, out),
        }


def skip(rows):
    measures = {}
    for k in CELLS:
        p = ref.predict(actor(k), rows)
        measures[k] = np.array(
            [
                x[~np.asarray(m["take"], bool)].sum()
                for x, (m, _) in zip(p, rows, strict=True)
            ]
        )
    return {
        "means": {k: float(x.mean()) for k, x in measures.items()},
        "contrasts": {
            a + "-" + b: paired(measures[a] - measures[b])
            for a, b in (*FACTORS, ("full", "control"))
        },
    }


def main(workers):
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g103_audit.py",
                "g103_probe.py",
                "g98_audit.py",
                "g91_audit.py",
                "g94_audit.py",
                "g89_audit.py",
                "results/graph89-panel.json",
                "g69_policy.py",
                "g102_bank.py",
                "g101_intervention.py",
            )
        },
        "heroes": {},
    }
    with patch.multiple(
        prior,
        actor=actor,
        ARMS=ARMS,
        settings=settings,
        stamp=stamp,
        COLD=LOW,
        SWAPS={},
        corrected=lambda k: ARMS[k].arm in CELLS,
    ):
        out["parity"] = {k: prior.validate(k) for k in ARMS}
    print("parity OK", flush=True)
    with (
        patch.multiple(ref, actor=actor, KEYS=KEYS),
        patch.object(prev, "actor", actor),
    ):
        for h in HEROES:
            rows = panel(h)
            fixed = [(m, repaired(r)) for m, r in rows]
            draft = ref.draft(rows)
            draft["actors"].pop("base")
            draft["actors"].update(
                {
                    k: v
                    for k, v in ref.draft(fixed)["actors"].items()
                    if k in ARMS and ARMS[k].arm in CELLS
                }
            )
            out["heroes"][h] = {
                "draft": draft,
                "skip": skip(fixed),
                "tracking": {
                    k: prev.tracking(fixed, k, steps=(128, 152)) for k in CELLS
                },
            }
    print("draft OK", flush=True)
    out["combat"] = combat(workers)
    Path("results/graph104-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        main(int(sys.argv[1]))
