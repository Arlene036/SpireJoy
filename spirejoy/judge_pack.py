"""Build a policy-free, stdlib-only JoyRM distribution and test it in isolation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from joyrm import MODEL, RewardModel
from judge_trial import ROOT
from v9_collect import digest, read


def pack():
    model = RewardModel()
    # Use exactly the producer's resource ledger, without its NumPy calibration code.
    src = Path("v9_score.py").read_text()
    ledger = src[src.index("class Lots:") : src.index("def fights(")]
    example = next(
        g
        for path in sorted((ROOT / "eval-binary").glob("Silent-*.gz"))
        for g in read(path)
        if g["won"]
    )
    cases = {
        "example_deck": {"deck": ["INFLAME", "TWIN_STRIKE"]},
        "example_run": {k: example[k] for k in ("deck", "bosses", "won")},
    }
    dest = ROOT / "JoyRM-1.zip"
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ZipFile(dest, "w", ZIP_DEFLATED) as z:
            for f in ["../LICENSE", "../NOTICE", "JOYRM.md"]:
                z.write(f, Path(f).name)
            for p in [
                MODEL,
                MODEL.with_name("__init__.py"),
                MODEL.with_name("__main__.py"),
                MODEL.with_name("evidence.py"),
            ]:
                z.write(p, "joyrm/" + p.name)
            z.writestr(
                "v9_score.py",
                "from collections import Counter, defaultdict, deque\n\n" + ledger,
            )
            for name, case in cases.items():
                z.writestr(name + ".json", json.dumps(case, allow_nan=False) + "\n")
                z.writestr(
                    name + "_score.json",
                    json.dumps(model.evaluate(case), allow_nan=False, indent=2) + "\n",
                )
        with ZipFile(dest) as z:
            if z.testzip():
                raise ValueError("invalid model package")
            z.extractall(folder)
        for name, case in cases.items():
            raw = subprocess.check_output(
                [sys.executable, "-E", "-S", "-m", "joyrm", name + ".json"],
                cwd=folder,
                env={"PATH": os.defpath},
            )
            if json.loads(raw) != model.evaluate(case):
                raise ValueError("unexpected score outside repository")
            print(name, "isolated OK", json.loads(raw)["build"])
    print(dest, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    pack()
