"""Assemble local inference weights and verify them against six complete runs."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from stride_collect import DEV, ROOT
from stride_fit import LABELS
from stride_views import run
from v9_collect import ROLES, digest, read

PUBLIC = "https://github.com/Arlene036/SpireJoy/blob/codex/firejoy-video-rules/"
FILES = [
    Path("STRIDE_USAGE.md"),
    Path("STRIDE.md"),
    Path("STRIDE_VIDEO.md"),
    Path("../LICENSE"),
    Path("../NOTICE"),
    Path("results/stride.json"),
    ROOT / "transfer.html",
    ROOT / "choices.html",
    ROOT / "review.html",
]


def resolve(match):
    url = match[1]
    if url.startswith(("https://", "#")):
        return match[0]
    name = Path(url.split("#")[0]).name
    if name in {p.name for p in FILES}:
        return "](" + name + ")"
    path = url[3:] if url.startswith("../") else "spirejoy/" + url
    return "](" + PUBLIC + path + ")"


def verify(folder, tag, role):
    for s in DEV:
        (g,) = read(ROOT / ("eval-" + tag) / f"{role}-{s}.gz")
        if g["won"]:
            del g["suffix"]
            if run(folder / tag, role, s, full=True) != g:
                raise ValueError(f"replay mismatch {tag} {role} {s}")
            print("Replay OK", tag, role, s, flush=True)
            return
    raise ValueError("no wins to replay")


def bundle():
    out = ROOT / "SpireJoy-Stride.zip"
    with TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        archive = folder / out.name
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=2) as z:
            for f in FILES:
                if f.suffix == ".md":
                    z.writestr(f.name, re.sub(r"\]\(([^)]+)\)", resolve, f.read_text()))
                else:
                    z.write(f, f.name)
            for tag in LABELS:
                for name in ("summary.json", "build.e2ew", "combat.e2ew", "draft.e2ew"):
                    z.write(ROOT / tag / name, tag + "/" + name)
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("archive verification failed")
            published = json.loads(z.read("stride.json"))["actors"]
            for tag in LABELS:
                actual = [
                    sha256(z.read(tag + "/" + s + ".e2ew")).hexdigest()
                    for s in ("build", "combat", "draft")
                ]
                if (
                    not actual
                    == json.loads(z.read(tag + "/summary.json"))["actors"]
                    == published[tag]
                ):
                    raise ValueError("weight digest mismatch")
            z.extractall(folder)
        with ThreadPoolExecutor(4) as pool:
            jobs = [
                pool.submit(verify, folder, tag, k) for tag in LABELS for k in ROLES
            ]
            for job in jobs:
                job.result()
        archive.replace(out)
    print(out, out.stat().st_size, digest(out))


if __name__ == "__main__":
    bundle()
