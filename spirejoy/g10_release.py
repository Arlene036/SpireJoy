"""Ship offline actors, relation parameters, isolated simulator and JoyRM. Test extraction."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g9_collect import ROLES, digest, read, weights
from g10_eval import DEST, KEYS
from g10_run import ARMS, BIN, OUT, policy
from g10_run import TEST as PANEL
from g10_sim import validate
from joy16_rewards import PACKAGE
from joyrm.joy16 import Joy16RewardModel

BUNDLE = OUT / "SpireToy-Graph10.zip"


def verify(tmp, k, role, src, *, panel=PANEL, judge_cls=Joy16RewardModel):
    s = next(s for s in panel if read(src / f"{role}-{s}.gz")[0]["won"])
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
    if json.loads(result) != json.loads(json.dumps(judge_cls().evaluate(got))):
        raise ValueError((k, role, "scorer mismatch"))


def package():
    report = json.loads(DEST.read_text())
    if report["reward"] != digest(PACKAGE) or report["sim"] != digest(BIN):
        raise ValueError("sim or reward mismatch")
    paths = {}
    models = {}
    for k in KEYS:
        actor = ARMS[k]
        if report["train"][actor]["actors"] != list(map(digest, weights(actor))):
            raise ValueError("stale release")
        paths[k] = validate(k)
        models[k] = {"actor": actor, "relation": policy(k), "engine": "message10"}
    archive(BUNDLE, 10, OUT, PANEL, paths, models)


def archive(
    bundle,
    edition,
    folder,
    panel,
    paths,
    models,
    *,
    executable=BIN,
    reviews=(),
    scorer=PACKAGE,
    judge_cls=Joy16RewardModel,
):
    # The simulator can share its build name with a policy directory.
    engine = executable.name
    if any(m["actor"] == engine for m in models.values()):
        engine = f"bin/{engine}"
        models = {k: {**m, "engine": engine} for k, m in models.items()}
    tmp = bundle.with_suffix(".partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for p in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..", p), p)
        z.write(executable, engine)
        z.write(scorer, scorer.name)
        z.write("g10_play.py", "play.py")
        z.write("mesh_loop.py")
        z.write("JOYRM16.md")
        z.write(f"GRAPH{edition}.md", "README.md")
        z.write(folder / "menus.html", "menus.html")
        for review in reviews:
            z.write(folder / review, review)
        z.writestr("policies.json", json.dumps(models, indent=2))
        for f in sorted(Path("results").glob(f"graph{edition}*.json")):
            z.write(f)
        for label in dict.fromkeys(x["actor"] for x in models.values()):
            for p in weights(label):
                z.write(p, label + "/" + p.name)
    with TemporaryDirectory() as tempdir:
        root = Path(tempdir)
        with ZipFile(tmp) as z:
            z.extractall(root)
        (root / engine).chmod(0o755)
        with ThreadPoolExecutor(10) as pool:
            jobs = [
                pool.submit(verify, root, k, h, src, panel=panel, judge_cls=judge_cls)
                for k, src in paths.items()
                for h in ROLES
            ]
            for job in jobs:
                job.result()
    print("verified", len(jobs), digest(tmp))
    tmp.replace(bundle)


if __name__ == "__main__":
    package()
