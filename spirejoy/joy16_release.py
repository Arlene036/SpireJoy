"""Build independent local artifacts. Check raw traces, scores and the isolated runtime."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from canopy_trial import DEV
from cohort_rewards import ROOT as CONTROL
from joy16_eval import actors, check
from joy16_observe import BINARY
from joy16_replay import strip
from joy16_report import OUT
from joy16_rewards import CASES, PACKAGE, ROOT, load
from mesh_loop import inspect
from v9_collect import ROLES, digest, read
from wake_release import score

JUDGE = ROOT / "JoyRM-16.zip"
DELIVERY = ROOT / "SpireJoy-Joy16.zip"


def examples():
    load()
    with ZipFile(JUDGE, "w", ZIP_DEFLATED) as archive:
        archive.write("JOYRM16.md", "README.md")
        archive.write("../LICENSE", "LICENSE")
        archive.write("../NOTICE", "NOTICE")
        for part in ("sts2-rs", "sts2-pycli", "sts2-wiki"):
            archive.write(Path("..", part, "LICENSE"), f"{part}/LICENSE")
        archive.write(PACKAGE, PACKAGE.name)
        archive.write(ROOT / "rewards.html", "rewards.html")
        record = (ROOT / "loop.json").read_bytes()
        archive.writestr("loop.json", record)
        archive.writestr(
            "loop-receipt.json", json.dumps(score(PACKAGE.resolve(), record))
        )
        for case in CASES:
            for suffix in (".json", "-receipt.json"):
                f = ROOT / (case + suffix)
                archive.write(f, f.name)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(JUDGE) as archive:
            archive.extractall(tmp)
        for case in (*CASES, "loop"):
            source = (tmp / (case + ".json")).read_bytes()
            expected = json.loads((tmp / (case + "-receipt.json")).read_text())
            if score(tmp / PACKAGE.name, source) != expected:
                raise ValueError("released example mismatch")
    print(JUDGE, digest(JUDGE), flush=True)


def verify_export(tmp, label, where):
    for role in ROLES:
        for seed in DEV:
            (g,) = read(where / f"{role}-{seed}.gz")
            if g["won"]:
                break
        else:
            raise ValueError("no release replay")
        log = tmp / (label + role + ".jsonl")
        loops = log.with_suffix(".loops")
        raw = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-S",
                tmp / "joy16_play.py",
                role,
                str(seed),
                "--policy",
                label,
                "--trace",
                log,
                "--loops",
                loops,
            ],
            cwd=tmp,
        )
        blob = log.read_bytes()
        if (
            digest(tmp / "simulator") != digest(BINARY)
            or json.loads(raw) != score(tmp / PACKAGE.name, blob)
            or (strip(json.loads(blob)) if label == "binary" else json.loads(blob)) != g
            or json.loads(loops.read_text())["bosses"]
            != json.loads(json.dumps([inspect(b) for b in g["bosses"].values()]))
            or json.loads(raw)["reward"] <= 0
        ):
            raise ValueError("release playback mismatch")
        print("verified", label, role, seed, flush=True)


def package():
    examples()
    for label in ("binary", "joy16"):
        actors(label)
    report = json.loads(OUT.read_text())
    if report["judge"] != digest(PACKAGE) or any(
        digest(Path(src)) != h for src, h in report["sources"].items()
    ):
        raise ValueError("outdated results")
    with ZipFile(DELIVERY, "w", ZIP_DEFLATED, compresslevel=3) as z:
        z.write(BINARY, "simulator")
        z.write("../LICENSE", "LICENSE")
        z.write("../NOTICE", "NOTICE")
        for part in ("sts2-rs", "sts2-pycli", "sts2-wiki"):
            z.write(Path("..", part, "LICENSE"), f"{part}/LICENSE")
        z.write("joy16_play.py")
        z.write("mesh_loop.py")
        z.write(OUT)
        for label, paths in (
            ("binary", actors("binary")),
            ("joy16", actors("joy16")),
        ):
            if list(map(digest, paths)) != report["actors"][label]:
                raise ValueError("outdated weights")
            z.write(
                (CONTROL if label == "binary" else ROOT) / label / "summary.json",
                f"{label}/summary.json",
            )
            for f, name in zip(paths, ("build", "combat", "draft"), strict=True):
                z.write(f, f"{label}/{name}.e2ew")
        for f in [
            JUDGE,
            PACKAGE,
            ROOT / "rewards.html",
            ROOT / "choices.html",
            Path("JOYRM16.md"),
        ]:
            z.write(f, f.name)
        z.write("JOY16.md", "README.md")
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(DELIVERY) as z:
            z.extractall(tmp)
        verify_export(tmp, "binary", check("dev", "binary"))
        verify_export(tmp, "joy16", check("dev", "joy16"))
    print(DELIVERY, digest(DELIVERY), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    if p.parse_args().full:
        package()
    else:
        examples()
