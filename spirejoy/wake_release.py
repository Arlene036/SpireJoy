"""Local self-contained judge, training examples and independent actor exports."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from canopy_trial import DEV
from tandem_collect import ROOT as TRAIN
from v9_collect import ROLES, digest, read
from wake_eval import actors, check
from wake_observe import BINARY
from wake_report import CASES, LABELS, OUTPUT
from wake_rewards import PACKAGE, ROOT, TABLE, verify

JUDGE = ROOT / "JoyRM-8.zip"
DELIVERY = ROOT / "SpireJoy-Wake.zip"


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
        archive.write("JOYRM8.md", "README.md")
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
        z.write("wake_play.py")
        z.write("ECHO.md")
        for label in LABELS:
            for f in actors(label):
                z.write(f, label + "/" + f.name)
        guide = (
            Path("WAKE.md")
            .read_text()
            .replace("(../README.md#training)", "(MODEL.md#training)")
            .replace("(README.md#local-setup)", "(SETUP.md#local-setup)")
        )
        z.writestr("README.md", guide)
        for ref in (
            "JOYRM8.md",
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
        z.write(TRAIN / "binary/summary.json", "binary/summary.json")
        z.write(OUTPUT)
        z.write("WAKE.md")
        for src in (
            "joyrm/wake.py",
            "wake_eval.py",
            "wake_rewards.py",
            "wake_report.py",
            "wake_fit.py",
            "wake_checks.py",
            "wake_stress.py",
            "wake_routes.py",
            "wake_transfer.py",
            "wake_observe.py",
            "ember_rewards.py",
            "joyrm/ember.py",
            "relay_trace.py",
            "TANDEM.md",
            "JOYRM6.md",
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
            ROOT / "wake/summary.json",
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
                where = check(label)
                for s in DEV:
                    (g,) = read(where / f"{role}-{s}.gz")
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
                        tmp / "wake_play.py",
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
