"""Local Apple Silicon release. Validate the extracted bundle against every cell."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel
from kg_build import CHECKED
from kg_rank import RANKED, RULE
from kg_report import ARMS, RANKED_FILE
from kg_run import BIN, EVAL, GRAPH, PRIOR, ROLES, ROOT, check, digest, read, weights

ZIP = ROOT / "SpireToy-Graph3.zip"


def verify(tmp, arm, scale, h, src, extra=None):
    for s in [extra] if extra is not None else EVAL:
        (g,) = read(src / f"{h}-{s}.gz")
        if extra is not None or g["won"]:
            break
    else:
        raise ValueError("missing winner")
    log = tmp / f"{arm}-{scale}-{h}-{s}.jsonl"
    cycles = log.with_suffix(".cycles.json")
    raw = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            tmp / "kg_play.py",
            h,
            str(s),
            "--policy",
            arm,
            "--scale",
            str(scale),
            "--trace",
            log,
            "--loops",
            cycles,
        ],
        cwd=tmp,
    )
    if json.loads(log.read_bytes()) != g:
        raise ValueError("different trajectory")
    if len(json.loads(cycles.read_text())["bosses"]) != (2 if g["won"] else 0):
        raise ValueError("incomplete loop audit")
    g.pop("kg")
    if json.loads(raw) != json.loads(json.dumps(Joy16RewardModel().evaluate(g))):
        raise ValueError("wrong receipt")
    print("verified", arm, scale, h, flush=True)


def release():
    report = json.loads(RANKED_FILE.read_text())
    with ZipFile(ZIP, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for x in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..", x), x)
        if digest(CHECKED) != report["observer"]["sim"]:
            raise ValueError("unverified observer")
        z.write(CHECKED, "simulator")
        z.write(RANKED, "ranked-simulator")
        z.write(RULE)
        for f in [
            PACKAGE,
            RANKED_FILE,
            Path("kg_play.py"),
            Path("mesh_loop.py"),
            Path("JOYRM16.md"),
        ]:
            z.write(f, f.name)
        for f in (GRAPH, PRIOR):
            z.write(f)
        for f in ("graph3.json", "graph-dose.json", "graph-support.json"):
            z.write(Path("results") / f)
        z.write("GRAPH3.md", "README.md")
        z.write(ROOT / "menus.html", "menus.html")
        for label in (*ARMS, "strong", "ranked"):
            paths = weights(label)
            r = report["train"][label]
            if (
                list(map(digest, paths)) != r["actors"]
                or r["model"] != digest(PACKAGE)
                or r["inputs"]["sim"] != digest(RANKED if label == "ranked" else BIN)
                or digest(GRAPH) != r["inputs"]["graph"]
                or (label == "ranked" and digest(RULE) != r["inputs"]["ranking"])
            ):
                raise ValueError("unverified artifacts")
            for f in paths:
                z.write(f, label + "/" + f.name)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(ZIP) as z:
            z.extractall(tmp)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [
                pool.submit(verify, tmp, l, k, h, check(l, k, False))
                for l, k in [
                    ("plain", 0),
                    ("plain", 1),
                    ("plain", 2),
                    ("guided", 0),
                    ("guided", 1),
                    ("strong", 0),
                    ("strong", 2),
                    ("plain", 3),
                    ("ranked", 0),
                    ("ranked", 3),
                ]
                for h in ROLES
            ]
            for h in ROLES:
                for f in check("plain", 2, False).glob(h + "-*.observer.json"):
                    s = int(f.name.split(".")[0].split("-")[1])
                    jobs.append(pool.submit(verify, tmp, "plain", 2, h, f.parent, s))
            for job in jobs:
                job.result()
    print(ZIP, digest(ZIP))


if __name__ == "__main__":
    release()
