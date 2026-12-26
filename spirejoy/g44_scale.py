"""Post-hoc inference ablation. All trained tensors and action temperatures stay fixed."""

import json
import shutil
import sys

from g26_eval import encode, identity
from g44_eval import play
from g44_play import OUT, POLICIES
from v8_collect import digest


def extend(*, install=False):
    b, d, t, c = POLICIES["joint44"]
    coefs = json.loads((d / "edges.json").read_text())["coefficients"]
    for scale, key in ((0, "off44"), (4, "heavy44")):
        dest = OUT / key
        config = {"coefficients": [v * scale for v in coefs]}
        if install:
            dest.mkdir(exist_ok=True)
            for f in ("build.e2ew", "combat.e2ew", "scratch.pt", "off.json"):
                shutil.copyfile(d / f, dest / f)
            (dest / "edges.json").write_text(encode(config))
            (dest / "training.json").write_text(
                encode({"model": identity(dest), "scale": scale})
            )
        if json.loads((dest / "edges.json").read_text()) != config or any(
            digest(dest / f) != digest(d / f)
            for f in ("build.e2ew", "combat.e2ew", "scratch.pt")
        ):
            raise ValueError("invalid inference ablation")
        POLICIES[key] = (b, dest, t, c)


if __name__ == "__main__":
    extend(install=True)
    for k in ("off44", "heavy44"):
        play(k, int(sys.argv[1]))
