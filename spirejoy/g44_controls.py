"""Additional frozen stage references evaluated after the first draft comparison."""

import json
import shutil
import sys
from pathlib import Path

from g26_eval import encode, identity
from g44_eval import play
from g44_play import OLD, OUT, POLICIES
from v8_collect import digest


def controls(*, install=False):
    for stage in ("joy", "strict"):
        src = OLD[stage + "43"]
        dest = OUT / stage
        proof = json.loads(Path("results/graph43.json").read_text())["locks"][
            stage + "43"
        ]["model"]
        if install:
            if identity(src) != proof:
                raise ValueError("old actor changed")
            dest.mkdir(exist_ok=True)
            for f in (
                "edges.json",
                "off.json",
                "build.e2ew",
                "combat.e2ew",
                "scratch.pt",
            ):
                shutil.copyfile(src / f, dest / f)
            (dest / "training.json").write_text(
                encode({"model": proof, "frozen": stage + "43"})
            )
        if identity(dest) != proof or digest(src / "scratch.pt") != digest(
            dest / "scratch.pt"
        ):
            raise ValueError("different from reference")
        POLICIES[stage + "44"] = (dest, dest, dest, None)


if __name__ == "__main__":
    controls(install=True)
    for key in ("joy44", "strict44"):
        play(key, int(sys.argv[1]))
