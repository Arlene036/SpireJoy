"""Post-hoc inference probes. Keep all learned tensors fixed and vary graph paths."""

import json
import sys

from g26_eval import encode
from g44_scale import extend
from g45_eval import play
from g45_play import ARMS, OUT, model
from v8_collect import digest


def probes(*, install=False):
    extend()
    d = OUT / "direct"
    target = OUT / "muted"
    source = json.loads((d / "model.json").read_text())
    if not source["graph"]:
        raise ValueError("missing learned graph channel")
    muted = {**source, "graph": False}
    original = json.loads((d / "training.json").read_text())
    if install:
        target.mkdir(exist_ok=True)
        (target / "model.json").write_text(encode(muted))
        (target / "training.json").write_text(
            encode(
                {
                    **original,
                    "derived_from": original["model"],
                    "inference_only": "muted",
                    "model": digest(target / "model.json"),
                }
            )
        )
    if json.loads((target / "model.json").read_text()) != muted:
        raise ValueError("trained weights changed")
    ARMS["zeroInput45"] = ("joint44", "tactical", "muted")
    ARMS["heavy45"] = ("heavy44", "tactical", "direct")
    for key in ("heavy45", "zeroInput45"):
        model(key)


if __name__ == "__main__":
    probes(install=True)
    for name in ("zeroInput45", "heavy45"):
        play(name, int(sys.argv[1]))
