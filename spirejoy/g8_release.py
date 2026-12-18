"""Ship offline actors, relation parameters, isolated simulator and JoyRM. Test extraction."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g8_collect import OUT, ROLES, digest, read, weights
from g8_collect import TEST as PANEL
from g8_eval import DEST, KEYS
from g8_run import BIN, label_for, policy, validate
from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel

BUNDLE = OUT / "SpireToy-Graph8.zip"


def verify(tmp, k, role, src):
    s = next(s for s in PANEL if read(src / f"{role}-{s}.gz")[0]["won"])
    (expected,) = read(src / f"{role}-{s}.gz")
    trace = tmp / f"{k}-{role}.jsonl"
    loops = trace.with_suffix(".loop")
    result = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            tmp / "play.py",
            role,
            str(s),
            "--policy",
            k,
            "--trace",
            trace,
            "--loops",
            loops,
        ],
        cwd=tmp,
    )
    got = json.loads(trace.read_text())
    if expected != got or len(json.loads(loops.read_text())["bosses"]) != 2:
        raise ValueError((k, role, "broken round trip"))
    got.pop("kg")
    if json.loads(result) != json.loads(json.dumps(Joy16RewardModel().evaluate(got))):
        raise ValueError((k, role, "scorer mismatch"))


def package():
    tmp = BUNDLE.with_suffix(".partial")
    report = json.loads(DEST.read_text())
    if report["reward"] != digest(PACKAGE) or report["sim"] != digest(BIN):
        raise ValueError("sim or reward mismatch")
    paths = {}
    models = {}
    for k in KEYS:
        actor = label_for(k)
        if k != "start" and report["train"][actor]["actors"] != list(
            map(digest, weights(actor))
        ):
            raise ValueError("stale release")
        paths[k] = validate(k)
        models[k] = {"actor": actor, "relation": policy(k), "engine": "gated8"}
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for p in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..", p), p)
        z.write(BIN, "gated8")
        z.write(PACKAGE, PACKAGE.name)
        z.write("g8_play.py", "play.py")
        z.write("mesh_loop.py")
        z.write("JOYRM16.md")
        z.write("GRAPH8.md", "README.md")
        z.write(OUT / "menus.html", "menus.html")
        z.writestr("policies.json", json.dumps(models, indent=2))
        for f in sorted(Path("results").glob("graph8*.json")):
            z.write(f)
        for label in dict.fromkeys(x["actor"] for x in models.values()):
            for p in weights(label):
                z.write(p, label + "/" + p.name)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with ZipFile(tmp) as z:
            z.extractall(root)
        (root / "gated8").chmod(0o755)
        with ThreadPoolExecutor(10) as pool:
            jobs = [
                pool.submit(verify, root, k, h, src)
                for k, src in paths.items()
                for h in ROLES
            ]
            for job in jobs:
                job.result()
    print("verified", len(jobs), digest(tmp))
    tmp.replace(BUNDLE)


if __name__ == "__main__":
    package()
