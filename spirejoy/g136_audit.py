"""Recompute the exported policies, including search-free and mapped decisions."""

from pathlib import Path
from unittest.mock import patch

import torch

import g129_audit as old
import g136_play as play
from g26_eval import encode
from v8_collect import digest


def main():
    torch.set_num_threads(1)
    out = {
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g136_audit.py",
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
            actor=old.panel.actor,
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
    for key in play.RAW:
        k = key.removesuffix("_net")
        a, b = [out["parity"][n]["actor"] for n in (k, k + "_net")]
        if a["files"] != b["files"] or a["source"] != b["source"]:
            raise ValueError("different networks")
        raw = dict(b["sampler"])
        raw["SPIRE_BLIND51"] = "3," + raw["SPIRE_BLIND51"].split(",", 1)[1]
        if raw != a["sampler"] or not b["sampler"]["SPIRE_BLIND51"].startswith("0,"):
            raise ValueError("not a search ablation")
    for key in play.HALF:
        k = key.removesuffix("_half")
        a, b = [out["parity"][n]["actor"] for n in (k, key)]
        cfg = dict(a["sampler"])
        cfg["SPIRE_BLIND51"] += ",500000,500000"
        if (
            a["files"] != b["files"]
            or a["source"] != b["source"]
            or b["sampler"] != cfg
        ):
            raise ValueError("changed more than search")
    Path("results/graph136-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
