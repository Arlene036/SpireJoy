"""Build independent local artifacts. Check raw traces, scores and the isolated runtime."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from canopy_trial import DEV
from joy16_observe import BINARY
from joy16_replay import strip
from joy16_rewards import PACKAGE, load
from joy17_eval import ALL, ROOT, actors, check
from joy17_report import OUT
from mesh_loop import inspect
from v9_collect import ROLES, digest, read
from wake_release import score

DELIVERY = ROOT / "SpireJoy-Joy17.zip"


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
                tmp / "joy17_play.py",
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
    load()
    for label in ALL:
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
        z.write("joy17_play.py")
        z.write("mesh_loop.py")
        z.write(OUT)
        for label in ALL:
            paths = actors(label)
            if list(map(digest, paths)) != report["actors"][label]:
                raise ValueError("outdated weights")
            z.write(
                paths[0].parent / "summary.json",
                f"{label}/summary.json",
            )
            for f, name in zip(paths, ("build", "combat", "draft"), strict=True):
                z.write(f, f"{label}/{name}.e2ew")
        for f in [
            PACKAGE,
            ROOT / "rewards.html",
            ROOT / "choices.html",
            Path("JOYRM16.md"),
        ]:
            z.write(f, f.name)
        z.write("JOY17.md", "README.md")
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(DELIVERY) as z:
            z.extractall(tmp)
        with ThreadPoolExecutor(max_workers=4) as pool:
            validations = [
                pool.submit(verify_export, tmp, label, check("dev", label))
                for label in ALL
            ]
            for job in validations:
                job.result()
    print(DELIVERY, digest(DELIVERY), flush=True)


if __name__ == "__main__":
    package()
