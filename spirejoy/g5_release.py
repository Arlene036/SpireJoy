"""Package the projected relation module with local policies, then verify extracted runs."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import kg_run
from g5_eval import CELLS, DEST, GRAPH, PACKAGE
from g5_memory import SIM
from g5_recheck import SOLO
from g5_run import EVAL, OUT, ROLES, check, digest, read, weights
from joyrm.joy16 import Joy16RewardModel

ZIP = OUT / "SpireToy-Graph5.zip"
LABELS = tuple(dict.fromkeys(l for l, _ in CELLS.values()))


def runner():
    s = Path("kg_play.py").read_text()
    i = s.index('    cli.add_argument(\n        "--policy"')
    j = s.index('    cli.add_argument("--trace"')
    s = (
        s[:i]
        + f"""    cli.add_argument("--policy", choices={LABELS!r},default="both5")
    cli.add_argument("--guide",choices=("off","forward","both","rotate"),default="both")
    cli.add_argument("--solo",action="store_true",help="Remove unavailable co-op targets from coverage")
"""
        + s[j:]
    )
    s = s.replace(
        '("ranked-simulator" if args.scale == 3 else "simulator")',
        '("solo" if args.solo else "memory")',
    )
    s = (
        s.replace("Graph3", "Graph5")
        .replace("SPIRE_K=str(args.scale)", "SPIRE_GUIDE=args.guide")
        .replace("Graph scale {args.scale:g}", "Graph {args.guide}")
    )
    s = s.replace(
        '    audit = g.pop("kg")',
        '    if g.get("cap"):\n        print("Capped",g["cap"],file=sys.stderr)\n    audit = g.pop("kg")',
    )
    if "args.scale" in s or "SPIRE_K" in s:
        raise ValueError("old interface leaked")
    return s


def pack(path, preflight):
    if not preflight:
        report = json.loads(DEST.read_text())
        if report["graph"] != digest(GRAPH) or report["scorer"] != digest(PACKAGE):
            raise ValueError("different pinned files")
        if report["actors"] != {l: list(map(digest, weights(l))) for l in LABELS}:
            raise ValueError("different policy")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for f in (
            "LICENSE",
            "NOTICE",
            "sts2-rs/LICENSE",
            "sts2-pycli/LICENSE",
            "sts2-wiki/LICENSE",
        ):
            z.write(Path("..", f), f)
        for b in (SIM, SOLO):
            stamp = OUT / (b.name + "-check.json")
            if digest(b) != json.loads(stamp.read_text())["deploy"]:
                raise ValueError("unverified memory")
            z.write(b, b.name)
            z.write(stamp, stamp.name)
        z.writestr("play.py", runner())
        z.write(PACKAGE, PACKAGE.name)
        z.write("mesh_loop.py")
        z.write("JOYRM16.md")
        z.write(OUT / "menus.html", "menus.html")
        if not preflight:
            z.write("GRAPH5.md", "README.md")
            for p in sorted(Path("results").glob("graph5*.json")):
                z.write(p)
        for label in LABELS:
            for p in weights(label):
                z.write(p, label + "/" + p.name)


def verify(tmp, label, mode, h, src, s, solo):
    (expected,) = read(src / f"{h}-{s}.gz")
    trace = tmp / f"{label}-{mode}-{h}-{s}.jsonl"
    args = [
        sys.executable,
        "-I",
        "-S",
        tmp / "play.py",
        h,
        str(s),
        "--policy",
        label,
        "--guide",
        mode,
        "--trace",
        trace,
        "--loops",
        trace.with_suffix(".loop"),
    ]
    if solo:
        args.append("--solo")
    score = json.loads(subprocess.check_output(args, cwd=tmp))
    actual = json.loads(trace.read_text())
    if mode == "off" and label in ("edgewin", "edgeplain"):
        # Old controls logged the unscaled graph even with zero guidance.
        for r in expected["kg"]:
            r[2] = [0.0] * len(r[2])
    if actual != expected:
        raise ValueError(
            (
                "replay drift",
                label,
                h,
                s,
                [k for k in expected if expected[k] != actual.get(k)],
            )
        )
    if len(json.loads(trace.with_suffix(".loop").read_text())["bosses"]) != (
        2 if actual["won"] else 0
    ):
        raise ValueError("audit mismatch")
    actual.pop("kg")
    if score != json.loads(json.dumps(Joy16RewardModel().evaluate(actual))):
        raise ValueError("wrong reward receipt")
    print("verified", label, mode, h, s, flush=True)


def main(preflight):
    tmpzip = ZIP.with_suffix(".partial")
    pack(tmpzip, preflight)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(tmpzip) as z:
            z.extractall(tmp)
        for p in ("solo", "memory"):
            (tmp / p).chmod(0o755)
        jobs = []
        with ThreadPoolExecutor(4) as pool:
            for name, (label, mode) in CELLS.items():
                old = name in ("w", "plain")
                if (
                    preflight
                    and not old
                    and not Path(OUT, f"eval-{label}-{mode}", "config.json").exists()
                ):
                    continue
                src = (
                    kg_run.check(label, 0, False) if old else check(label, mode, False)
                )
                for h in ROLES:
                    seeds = [s for s in EVAL if (src / f"{h}-{s}.gz").exists()]
                    if preflight and len(seeds) != len(EVAL):
                        continue
                    if seeds != EVAL:
                        raise ValueError("incomplete sample")
                    games = {s: read(src / f"{h}-{s}.gz")[0] for s in seeds}
                    win = next(s for s, g in games.items() if g["won"])
                    for s in [win, *[i for i, g in games.items() if g.get("cap")]]:
                        jobs.append(
                            pool.submit(verify, tmp, label, mode, h, src, s, False)
                        )
            for f in (OUT / "solo").glob("*.gz"):
                h, s = f.stem.split("-")
                jobs.append(
                    pool.submit(verify, tmp, "both5", "both", h, f.parent, int(s), True)
                )
            for job in jobs:
                job.result()
    print(len(jobs), "replays", digest(tmpzip))
    if preflight:
        tmpzip.unlink()
    else:
        tmpzip.replace(ZIP)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preflight", action="store_true")
    main(cli.parse_args().preflight)
