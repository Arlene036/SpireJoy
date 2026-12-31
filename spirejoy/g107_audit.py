"""Audit live PPO probabilities and graph-on/off comparisons with immutable decision panels."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as choices
import g94_audit as ranking
import g101_intervention as intervention
import g103_audit as sampling
import g104_audit as panel
from g26_eval import HEROES, encode
from g89_audit import panel as offers
from g98_audit import repaired
from g107_play import ARMS, CELLS, COST, FACTORS, KEYS, folder, settings, stamp
from v8_collect import digest


def combat(n):
    rows = panel.read()
    roots = [
        job for job, _ in map(json.loads, panel.INDEX.read_text().splitlines()[1:])
    ]
    offsets = {}
    scores = {}
    with (
        ThreadPoolExecutor(n) as pool,
        patch.object(intervention, "settings", settings),
    ):
        for k in CELLS:
            offsets[k] = list(pool.map(intervention.replay, [(j, k, 0) for j in roots]))
            scores[k + "_net"] = panel.probabilities(panel.actor(k), rows)
    ref = panel.probabilities(panel.prior.actor("fixed"), rows)
    err = max(
        float(np.ptp(0.3 * r["logits"] - np.log(x.clip(1e-35)) - v))
        for r, x, v in zip(rows, ref, offsets["control"], strict=True)
    )
    if err > 5e-4:
        raise ValueError(("legacy replay", err))
    for k in (*CELLS, "front", "back"):
        net = scores[ARMS[k].arm + "_net"]
        scores[k + "_net"] = net
        values = offsets[{"front": "full", "back": "control"}.get(k, k)]
        scores[k] = [
            panel.prob(np.log(p.clip(1e-35)) + v)
            for p, v in zip(net, values, strict=True)
        ]
    pairs = FACTORS + (
        ("full", "control"),
        ("full", "front"),
        ("front", "control"),
        ("back", "control"),
        ("full", "back"),
    )
    with patch.object(panel.probe, "PAIRS", pairs):
        return {
            "index": digest(panel.INDEX),
            "max_error": err,
            "groups": panel.probe.summarize(rows, scores),
        }


def main(n):
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "heroes": {},
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g104_audit.py",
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
    }
    with (
        torch.no_grad(),
        patch.multiple(panel, ARMS=ARMS, CELLS=CELLS, FACTORS=FACTORS, folder=folder),
        patch.multiple(
            sampling,
            actor=panel.actor,
            ARMS=ARMS,
            settings=settings,
            stamp=stamp,
            COLD=COST,
            SWAPS={},
            corrected=lambda k: ARMS[k].arm in CELLS,
        ),
        patch.multiple(choices, actor=panel.actor, KEYS=KEYS),
        patch.object(ranking, "actor", panel.actor),
    ):
        out["parity"] = {k: sampling.validate(k) for k in ARMS}
        print("parity OK", flush=True)
        for h in HEROES:
            rows = offers(h)
            fixed = [(m, repaired(r)) for m, r in rows]
            draft = choices.draft(rows)
            draft["actors"].pop("base")
            draft["actors"].update(
                {k: v for k, v in choices.draft(fixed)["actors"].items() if k in CELLS}
            )
            out["heroes"][h] = {
                "draft": draft,
                "skip": panel.skip(fixed),
                "tracking": {
                    k: ranking.tracking(fixed, k, steps=(128, 152)) for k in CELLS
                },
            }
    print("draft OK", flush=True)
    # The fixed reference actor for combat probes must use its original checkpoint.
    with (
        torch.no_grad(),
        patch.multiple(panel, ARMS=ARMS, CELLS=CELLS, FACTORS=FACTORS, folder=folder),
    ):
        out["combat"] = combat(n)
    Path("results/graph107-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
