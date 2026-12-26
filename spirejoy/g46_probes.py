"""Post-hoc checks on complete games, using the exact same trained parameters."""

import json
import sys

from g26_eval import encode
from g44_scale import extend
from g46_eval import play
from g46_play import ARMS, HEADS, OUT, model
from v8_collect import digest


def probes(install=False):
    extend()
    source = HEADS["swap"]
    head = json.loads((source / "model.json").read_text())
    info = json.loads((source / "training.json").read_text())
    if not head["graph"] or digest(source / "model.json") != info["model"]:
        raise ValueError("unverified starting actor")
    stripped = {**head, "graph": False}
    dest = OUT / "heads/muted"
    if install:
        dest.mkdir(exist_ok=True)
        (dest / "model.json").write_text(encode(stripped))
        (dest / "training.json").write_text(
            encode(
                {
                    **info,
                    "study": "muted",
                    "derived_from": info["model"],
                    "model": digest(dest / "model.json"),
                    "inference_only": "no graph fields",
                }
            )
        )
    if json.loads((dest / "model.json").read_text()) != stripped:
        raise ValueError("learned weights changed")
    HEADS["muted"] = dest
    ARMS["prior46"] = ("joint44", "tactical", "muted")
    ARMS["heavy46"] = ("heavy44", "tactical", "swap")
    for key in ("prior46", "heavy46"):
        model(key)


if __name__ == "__main__":
    probes(True)
    for key in ("prior46", "heavy46"):
        play(key, int(sys.argv[1]))
