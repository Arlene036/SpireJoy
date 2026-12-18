"""Local self-contained judge, training examples and independent actor exports."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from canopy_trial import DEV
from rise_bundle import PACKAGE, verify
from rise_capture import BINARY, ROOT
from rise_eval import actors
from rise_report import LABELS, OUTPUT
from rise_rewards import TABLE
from v9_collect import ROLES, digest, read

JUDGE = ROOT / "JoyRM-4.zip"
DELIVERY = ROOT / "SpireJoy-Rise.zip"
CASES = ("growth_bonus", "gap_cost")


def score(path, source):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", path.resolve()], cwd=path.parent, input=source
        )
    )


def examples():
    verify(PACKAGE)
    if digest(PACKAGE) != json.loads(TABLE.read_text())["signature"]["model"]:
        raise ValueError("wrong reward model")
    with ZipFile(JUDGE, "w", ZIP_DEFLATED) as archive:
        archive.write("JOYRM4.md", "README.md")
        archive.write("JOYRM3.md")
        archive.write("joyrm/lasting.py")
        archive.write(PACKAGE, PACKAGE.name)
        for case in CASES:
            for suffix in (".json", "-receipt.json"):
                f = ROOT / (case + suffix)
                archive.write(f, f.name)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(JUDGE) as archive:
            archive.extractall(tmp)
        for case in CASES:
            source = (tmp / (case + ".json")).read_bytes()
            expected = json.loads((tmp / (case + "-receipt.json")).read_text())
            if score(tmp / PACKAGE.name, source) != expected:
                raise ValueError("released example mismatch")
    print(JUDGE, digest(JUDGE), flush=True)


def package():
    examples()
    with ZipFile(DELIVERY, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for label in LABELS:
            for f in actors(label):
                z.write(f, label + "/" + f.name)
        guide = (
            Path("RISE.md")
            .read_text()
            .replace("(../README.md#training)", "(MODEL.md#training)")
            .replace("(README.md#local-setup)", "(SETUP.md#local-setup)")
        )
        z.writestr("README.md", guide)
        for ref in (
            "JOYRM4.md",
            "JOYRM3.md",
            "joyrm/lasting.py",
            "rise_fit.py",
            "pulse_reward.py",
            "V8_FORK_RESULTS.md",
            "CANOPY.md",
            "README.md",
            "../README.md",
        ):
            z.write(
                ref, {"README.md": "SETUP.md", "../README.md": "MODEL.md"}.get(ref, ref)
            )
        z.write(OUTPUT)
        for f in (
            PACKAGE,
            JUDGE,
            ROOT / "rewards.html",
            ROOT / "rise/summary.json",
        ):
            z.write(f, f.name)
    # Play complete winning runs from extracted weights. Require exact JSON matches.
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(DELIVERY) as z:
            z.extractall(tmp)
        for label in LABELS:
            path = tmp / label
            for role in ROLES:
                for s in DEV:
                    (g,) = read(ROOT / ("eval-" + label) / f"{role}-{s}.gz")
                    if g["won"]:
                        break
                else:
                    raise ValueError("no release replay")
                cmd = [
                    BINARY,
                    path / "build.e2ew",
                    path / "combat.e2ew",
                    role,
                    str(s),
                    "eval",
                    "-",
                    "--draft",
                    path / "draft.e2ew",
                ]
                blob = subprocess.check_output(cmd)
                if (
                    json.loads(blob) != g
                    or score(tmp / PACKAGE.name, blob)["reward"] <= 0
                ):
                    raise ValueError("release playback mismatch")
                print("verified", label, role, s, flush=True)
    print(DELIVERY, digest(DELIVERY), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    if p.parse_args().full:
        package()
    else:
        examples()
