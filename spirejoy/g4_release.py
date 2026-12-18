"""Bundle the nine offline policies and test extracted trajectories and JoyRM receipts."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from g4_collect import ROOT
from g4_eval import CELLS, LABELS, REPORT
from g4_guard import GUARD
from joy16_rewards import PACKAGE
from kg_build import CHECKED, GRAPH, PRIOR
from kg_rank import RANKED, RULE
from kg_release import verify
from kg_run import ROLES, check, digest, weights

ZIP = ROOT / "SpireToy-Graph4.zip"


def runner():
    s = Path("kg_play.py").read_text()
    a = 'choices=("plain", "guided", "strong", "ranked"), default="plain"'
    if s.count(a) != 1:
        raise ValueError("runner source drift")
    s = s.replace(a, f'choices={LABELS!r}, default="edgecontext"').replace(
        "Graph3", "Graph4"
    )
    s = s.replace(
        '    audit = g.pop("kg")',
        '    if "cap" in g:\n        print("Run capped", g["cap"],file=sys.stderr)\n    audit = g.pop("kg")',
    )
    return s


def package():
    report = json.loads(REPORT.read_text())
    audit = json.loads(Path("results/graph4-caps.json").read_text())
    if any(
        digest(path) != report[k]
        for path, k in [
            (PACKAGE, "scorer"),
            (RULE, "normalizer"),
            (RANKED, "ranked"),
            (CHECKED, "observer"),
        ]
    ) or audit["sim"] != digest(GUARD):
        raise ValueError("changed tools")
    tmpzip = ZIP.with_suffix(".partial")
    with ZipFile(tmpzip, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for name in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..", name), name)
        z.write(GUARD, "simulator")
        z.write(RANKED, "ranked-simulator")
        z.writestr("kg_play.py", runner())
        z.write(PACKAGE, PACKAGE.name)
        z.write("GRAPH4.md", "README.md")
        z.write(ROOT / "menus.html", "menus.html")
        for p in [
            GRAPH,
            PRIOR,
            RULE,
            REPORT,
            Path("results/graph4-dose.json"),
            Path("results/graph4-caps.json"),
            Path("results/graph4-forks.json"),
            Path("mesh_loop.py"),
            Path("JOYRM16.md"),
        ]:
            z.write(p)
        for label in LABELS:
            r = report["train"][label]
            if (
                r["actors"] != list(map(digest, weights(label)))
                or digest(GRAPH) != r["graph"]
            ):
                raise ValueError("different graph or policy")
            for f in weights(label):
                z.write(f, label + "/" + f.name)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(tmpzip) as z:
            z.extractall(tmp)
        with ThreadPoolExecutor(8) as pool:
            jobs = []
            for label, scale, _ in CELLS:
                src = check(label, scale, False)
                for h in ROLES:
                    jobs.append(pool.submit(verify, tmp, label, scale, h, src))
                    for suffix in ["cap", "observer"]:
                        for f in src.glob(f"{h}-*.{suffix}.json"):
                            s = int(f.name.split(".")[0].split("-")[1])
                            jobs.append(
                                pool.submit(verify, tmp, label, scale, h, src, s)
                            )
            for job in jobs:
                job.result()
    tmpzip.replace(ZIP)
    print(len(jobs), ZIP, digest(ZIP))


if __name__ == "__main__":
    package()
