"""Audit live PPO probabilities and graph-on/off comparisons with immutable decision panels."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

import g91_audit as choices
import g94_audit as ranking
import g103_audit as sampling
import g104_audit as panel
from g26_eval import HEROES, encode
from g89_audit import panel as offers
from g98_audit import repaired
from g105_extra_eval import ARMS, CELLS, KEYS, folder, settings, stamp
from g105_play import FACTORS as primary
from g105_play import LOW
from v8_collect import digest

FACTORS = (*primary, ("banked", "full"))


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
            COLD=LOW,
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
        out["combat"] = panel.combat(n)
    Path("results/graph105-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
