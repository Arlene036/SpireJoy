"""Attach additional passive evidence to the same source games as Relay."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from axis_rollout import OPENINGS, actors
from axis_rollout import ROOT as SOURCE
from flux_reward import possible, term
from horizon_collect import WORK
from pulse_trace import without_extra
from relay_cache import manifest, paths
from relay_trace import snapshots
from v9_collect import ROLES, digest, read

ROOT = Path("runs/flux")
BINARY = WORK / "target/release/examples/flux_observer"
PIN = "687f81daad2e8f16ed50191e8e947f6a0bd80b41e57df16798d3eff398ef1243"


def build():
    src = WORK / "examples/prism.rs"
    if digest(src) != PIN:
        raise ValueError("unexpected training collector")
    text = snapshots(src.read_text())
    anchor = "let mut roots = BTreeMap::new();"
    if text.count(anchor) != 1:
        raise ValueError("unexpected entry")
    path = WORK / "examples/flux_observer.rs"
    path.write_text(text.replace(anchor, "DETAIL.set(true);\n    " + anchor))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "flux_observer",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def original(trace):
    suffix = trace.pop("suffix")
    for b in [*trace["bosses"].values(), *suffix]:
        for _, (*_, e) in b["events"]:
            if e[0] in ("play", "finish"):
                e.pop()
    slim = without_extra(trace)
    slim["suffix"] = list(
        without_extra({"bosses": dict(enumerate(suffix))})["bosses"].values()
    )
    return slim


def observe(args):
    role, seed, weights = args
    files, _ = paths("binary", role, seed)
    (game,) = read(files[0])
    row = {"trace": digest(files[0]), "delayed": 0.0, "replayed": False}
    if not game["won"] or not any(map(possible, game["bosses"].values())):
        return row
    with TemporaryDirectory(dir=ROOT) as temp:
        dest = Path(temp) / "sample.bin"
        trace = json.loads(
            subprocess.check_output(
                [
                    BINARY,
                    *weights[:2],
                    role,
                    str(seed),
                    "train",
                    str(dest),
                    "--draft",
                    weights[2],
                ]
            )
        )
        row.update(delayed=term(trace), replayed=True)
        if original(trace) != game or any(
            digest(a) != digest(b)
            for a, b in zip(files[1:], [dest, dest.with_suffix(".bin.h")], strict=True)
        ):
            raise ValueError("observer drift")
    return row


def collect(jobs):
    ROOT.mkdir(parents=True, exist_ok=True)
    source = manifest("binary")
    if source[1:4] != json.loads((SOURCE / "next-binary.json").read_text())["actors"]:
        raise ValueError("unknown actors")
    weights = actors("binary")
    result = {"program": digest(BINARY), "source": source, "roles": {}}
    for role in ROLES:
        rows = []
        with ThreadPoolExecutor(jobs) as pool:
            for r in pool.map(observe, [(role, s, weights) for s in OPENINGS]):
                rows.append(r)
                if len(rows) % 16 == 0:
                    print(
                        role,
                        len(rows),
                        sum(x["replayed"] for x in rows),
                        sum(x["delayed"] > 0 for x in rows),
                        flush=True,
                    )
        result["roles"][role] = rows
    tmp = ROOT / "observation.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(ROOT / "observations.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.build:
        build()
    collect(args.jobs)
