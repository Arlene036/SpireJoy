"""Recompute the exported policies, including search-free and mapped decisions."""

from pathlib import Path
from unittest.mock import patch

import torch

import g129_audit as old
import g138_model as model
import g139_play as play
from g26_eval import encode
from v8_collect import digest


def actor(k):
    return model.Actor(play.folder(play.ARMS[k]), k if k in play.PROBES else "edges")


def main():
    torch.set_num_threads(1)
    out = {
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g139_audit.py",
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
            sample=old.sample,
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
    a = out["parity"]["joint"]["actor"]
    base = actor("joint")
    for k, f in play.PROBES.items():
        b = out["parity"][k]["actor"]
        env = dict(a["sampler"])
        env["SPIRE_RELATION"] = str(play.folder(play.ARMS[k]) / (k + ".json"))
        if (
            b["source"] != a["source"]
            or b["sampler"] != env
            or not torch.equal(actor(k).link, base.link * f)
        ):
            raise ValueError("multiple ablations")
    Path("results/graph139-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
