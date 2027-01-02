"""Recompute the exported policies, including search-free and mapped decisions."""

from pathlib import Path
from unittest.mock import patch

import torch

import g129_audit as old
import g138_model as model
import g140_play as play
from g26_eval import encode
from v8_collect import digest


def actor(k):
    return model.Actor(play.folder(play.ARMS[k]), k if k in play.PROBES else "edges")


def sample(k, h, s, run):
    for tag, row in old.sample(k, h, s, run):
        if tag == "combat" and row["dtype"] == 2 and k in ("joint", "bridge"):
            row["edge"][:, 0] *= 0.25
        yield tag, row


def main():
    torch.set_num_threads(1)
    out = {
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g140_audit.py",
                "g138_model.py",
                "g129_audit.py",
                "g104_audit.py",
                "g103_audit.py",
                "g89_audit.py",
                "g57_validate.py",
                "g69_policy.py",
                "g122_gain.py",
            )
        },
        "parity": {},
    }
    with (
        torch.no_grad(),
        patch.multiple(old, ARMS=play.ARMS, gains=play.gains),
        patch.multiple(old.panel, ARMS=play.ARMS, folder=play.folder),
        patch.multiple(
            old.sampling,
            actor=actor,
            sample=sample,
            ARMS=play.ARMS,
            settings=play.settings,
            stamp=play.stamp,
            COLD=play.ARMS,
            SWAPS={},
            corrected=lambda k: k not in play.REF,
        ),
    ):
        for k in play.ARMS:
            out["parity"][k] = old.sampling.validate(k)
            print(k, "ok", flush=True)
    Path("results/graph140-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
