"""Local self-contained judge, training examples and independent actor exports."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from canopy_trial import DEV
from echo_observe import BINARY
from tandem_collect import ROOT
from tandem_eval import actors
from tandem_report import LABELS, OUTPUT
from tandem_rewards import PACKAGE, TABLE, verify
from v9_collect import ROLES, digest, read

JUDGE = ROOT / "JoyRM-6.zip"
DELIVERY = ROOT / "SpireJoy-Tandem.zip"
CASES = ("impact", "growth", "isolation", "rejected")


def score(path, source):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", path.resolve()], cwd=path.parent, input=source
        )
    )


def examples():
    verify(PACKAGE)
    if digest(PACKAGE) != json.loads(TABLE.read_text())["signature"]["package"]:
        raise ValueError("wrong reward model")
    with ZipFile(JUDGE, "w", ZIP_DEFLATED) as archive:
        archive.write("JOYRM6.md", "README.md")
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
        z.write(BINARY, "simulator")
        z.write("tandem_play.py")
        z.write("ECHO.md")
        for label in LABELS:
            for f in actors(label):
                z.write(f, label + "/" + f.name)
        guide = (
            Path("TANDEM.md")
            .read_text()
            .replace("(../README.md#training)", "(MODEL.md#training)")
            .replace("(README.md#local-setup)", "(SETUP.md#local-setup)")
        )
        z.writestr("README.md", guide)
        for ref in (
            "JOYRM6.md",
            "JOYRM4.md",
            "JOYRM3.md",
            "joyrm/lasting.py",
            "tandem_fit.py",
            "rise_fit.py",
            "pulse_reward.py",
            "V8_FORK_RESULTS.md",
            "CANOPY.md",
            "RISE.md",
            "README.md",
            "../README.md",
        ):
            if ref == "../README.md":
                model = Path(ref).read_text().replace("(spirejoy/", "(")
                z.writestr(
                    "MODEL.md",
                    model.replace("(README.md#local-setup)", "(SETUP.md#local-setup)"),
                )
            else:
                z.write(ref, "SETUP.md" if ref == "README.md" else ref)
        z.write(ROOT / "binary/summary.json", "binary/summary.json")
        z.write(OUTPUT)
        z.write("TANDEM.md")
        for src in (
            "tandem_rewards.py",
            "joyrm/tandem.py",
            "tandem_collect.py",
            "tandem_data.py",
            "tandem_eval.py",
            "tandem_report.py",
            "tandem_hold.py",
            "tandem_forks.py",
            "tandem_probe.py",
            "tandem_alignment.py",
            "tandem_checks.py",
            "echo_spend.py",
            "echo_observe.py",
            "joyrm/echo.py",
            "joyrm/realized.py",
            "CHORD_METHODS.md",
            "axis_rollout.py",
            "canopy_collect.py",
            "chord_loss.py",
        ):
            z.write(src)
        for f in (
            PACKAGE,
            JUDGE,
            ROOT / "rewards.html",
            ROOT / "forks.html",
            ROOT / "tandem/summary.json",
            ROOT / "choices.html",
        ):
            z.write(f, f.name)
    # Play complete winning runs from extracted weights. Require exact JSON matches.
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(DELIVERY) as z:
            z.extractall(tmp)
        for label in LABELS:
            for role in ROLES:
                for s in DEV:
                    (g,) = read(ROOT / ("eval-" + label) / f"{role}-{s}.gz")
                    if g["won"]:
                        break
                else:
                    raise ValueError("no release replay")
                log = tmp / (label + role + ".jsonl")
                raw = subprocess.check_output(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        tmp / "tandem_play.py",
                        role,
                        str(s),
                        "--policy",
                        label,
                        "--trace",
                        log,
                    ],
                    cwd=tmp,
                )
                blob = log.read_bytes()
                if (
                    digest(tmp / "simulator") != digest(BINARY)
                    or json.loads(raw) != score(tmp / PACKAGE.name, blob)
                    or json.loads(blob) != g
                    or json.loads(raw)["reward"] <= 0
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
