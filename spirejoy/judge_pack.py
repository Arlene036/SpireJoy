"""Build a policy-free, stdlib-only JoyRM distribution and test it in isolation."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from joyrm import MODEL, RewardModel
from joyrm.realized import RealizedRewardModel
from joyrm.reuse import ReuseRewardModel
from joyrm.review import audit
from judge_trial import ROOT
from proof_trial import ROOT as PROOF
from recur_trial import ROOT as RECUR
from v9_collect import digest, read


def pack(version=1):
    model = {1: RewardModel, 2: RealizedRewardModel, 3: ReuseRewardModel}[version]()
    root = {1: ROOT, 2: PROOF, 3: RECUR}[version]
    # Use exactly the producer's resource ledger, without its NumPy calibration code.
    src = Path("v9_score.py").read_text()
    ledger = src[src.index("class Lots:") : src.index("def fights(")]
    example = next(
        g
        for path in sorted((root / "eval-binary").glob("Silent-*.gz"))
        for g in read(path)
        if g["won"]
    )
    cases = {
        "example_deck": {"deck": ["INFLAME", "TWIN_STRIKE"]},
        "example_run": {k: example[k] for k in ("deck", "bosses", "won")},
    }
    if version >= 2:
        paid = next(
            g
            for path in sorted((root / "eval-binary").glob("Ironclad-*.gz"))
            for g in read(path)
            if g["won"] and model.evaluate(g)["realized"] > 0
        )
        cases["example_paid"] = {k: paid[k] for k in ("deck", "bosses", "won")}
    dest = root / f"JoyRM-{version}.zip"
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        candidate = folder / dest.name
        with ZipFile(candidate, "w", ZIP_DEFLATED) as z:
            if version >= 2:
                z.write("JOYRM2.md")
            if version == 3:
                z.write("JOYRM3.md")
            for f in ["../LICENSE", "../NOTICE", "JOYRM.md"]:
                z.write(f, Path(f).name)
            for p in [
                MODEL,
                MODEL.with_name("__init__.py"),
                MODEL.with_name("realized.py"),
                MODEL.with_name("evidence.py"),
                MODEL.with_name("reuse.py"),
                MODEL.with_name("review.py"),
            ]:
                z.write(p, "joyrm/" + p.name)
            entry = MODEL.with_name("__main__.py").read_text()
            z.writestr(
                "joyrm/__main__.py",
                entry.replace("DEFAULT_VERSION = 3", f"DEFAULT_VERSION = {version}"),
            )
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
        with ZipFile(candidate) as z:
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
            report = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-E",
                        "-S",
                        "-m",
                        "joyrm",
                        "--audit",
                        name + ".json",
                    ],
                    cwd=folder,
                    env={"PATH": os.defpath},
                )
            )
            expected = model.evaluate(case)
            if report != {**expected, "audit": audit(model, case, expected)}:
                raise ValueError("unexpected audit outside repository")
            print(name, "isolated OK", json.loads(raw)["build"])
        candidate.replace(dest)
    print(dest, dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--version", type=int, choices=[1, 2, 3], default=1)
    pack(cli.parse_args().version)
