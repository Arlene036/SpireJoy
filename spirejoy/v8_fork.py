"""Card-agnostic paired forks from the locked V8-B pilot."""

import argparse
import gzip
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v8_collect import ACTOR, BASE, ROLES, digest
from v8_collect import ROOT as PILOT

ROOT = Path("runs/v8fork")
SIM = Path("target/release/examples/v8_fork")
STARTS = range(88210000, 88210016)
TEST = range(88230000, 88230048)
REPS = 2


def schedule():
    for i, s in enumerate(STARTS):
        for role in ROLES:
            # Split by entire start, across both characters and all sibling branches.
            yield (
                role,
                s,
                "validation" if i % 4 == 3 else "train",
                i + 1 if i < 3 else 0,
            )


def weights(label):
    if label == "instinct":
        return BASE, BASE
    if label == "extended":
        return ROOT / "extended_build.e2ew", ROOT / "extended_combat.e2ew"
    if label == "balanced":
        return ROOT / "balanced_build.e2ew", ROOT / "balanced_combat.e2ew"
    if label == "ppo_only":
        return ROOT / "ppo_build.e2ew", ROOT / "ppo_combat.e2ew"
    root = ROOT if label == "fork" else PILOT
    return root / "build.e2ew", root / "combat.e2ew"


def provenance(label):
    b, c = weights(label)
    return {
        "build": digest(b),
        "combat": digest(c),
        "sim": digest(SIM if label == "sample" else ACTOR),
        "kind": label,
        "schedule": [list(row) for row in schedule()]
        if label == "sample"
        else list(TEST),
        "repeats": REPS if label == "sample" else 1,
    }


def verify(label):
    if provenance(label) != json.loads((ROOT / label / "manifest.json").read_text()):
        raise ValueError(f"Stale {label} cache")


def path(label, role, s):
    return ROOT / label / f"{role}-{s}.gz"


def extract_screens(dump, loc, game):
    # Preserve public reward inputs for exact, same-state comparisons only.
    menu = shops = removes = 0
    shop_floors = set()
    with dump.open("rb") as src, gzip.open(loc, "wb", compresslevel=1) as dest:
        for line in src:
            pick = json.loads(next(src))
            if b'"dtype":10,' in line:
                screen = json.loads(line)
                floor, opts, c = game["picks"][menu]
                if (screen["floor"], screen["cls_kind"], pick["pick"]) != (
                    floor,
                    [k for k, _ in opts],
                    c,
                ):
                    raise ValueError("Greedy trace mismatch")
                dest.write(line)
                menu += 1
            elif b'"dtype":14,' in line:
                screen = json.loads(line)
                shops += 1
                shop_floors.add(screen["floor"])
                removes += int(screen["cls_kind"][pick["pick"]] == 27)
    if menu != len(game["picks"]):
        raise ValueError("Missing reward states")
    return {
        "shop_decisions": shops,
        "shop_floors": len(shop_floors),
        "removals": removes,
    }


def collect(label, jobs):
    dest = ROOT / label
    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / "manifest.json"
    if not stamp.exists():
        stamp.write_text(json.dumps(provenance(label), indent=2))
    verify(label)
    b, c = weights(label)
    sample = label == "sample"
    inputs = schedule() if sample else ((r, s, "test", 0) for s in TEST for r in ROLES)

    def task(item):
        role, s, split, practice = item
        target = path(label, role, s)
        screens = target.with_suffix(".screens.gz")
        if target.exists() and (label != "fork" or screens.exists()):
            return
        cmd = [SIM if sample else ACTOR, b, c, role, str(s)] + (
            [str(REPS), str(practice)] if sample else ["greedy"]
        )
        tmp = target.with_suffix(".part")
        roots = ends = 0
        with (
            tempfile.TemporaryDirectory(dir=dest) as td,
            subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                env=dict(os.environ, STS2_E2E_ROW_DUMP=str(Path(td) / "rows"))
                if label == "fork"
                else None,
            ) as proc,
            gzip.open(tmp, "wb", compresslevel=1) as f,
        ):
            last = None
            for last in proc.stdout:
                if label != "fork":
                    f.write(last)
                if sample and b'"root":' in last:
                    roots += 1
                    print("menu", role, s, roots, flush=True)
                if sample and b'"branch":' in last:
                    ends += 1
            if proc.wait() or last is None:
                raise RuntimeError(cmd)
            d = json.loads(last)
            if d.get("outcome") not in ("won", "lost") or (
                sample and not d.get("done")
            ):
                raise ValueError(cmd)
            if label == "fork":
                d.update(extract_screens(Path(td) / "rows", screens, d))
                f.write(json.dumps(d).encode() + b"\n")
        tmp.replace(target)
        print("done", label, split, role, s, roots, ends, d["outcome"], flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(task, inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "labels",
        nargs="+",
        choices=[
            "sample",
            "instinct",
            "parent",
            "ppo_only",
            "fork",
            "balanced",
            "extended",
        ],
    )
    parser.add_argument("--jobs", type=int, default=8)
    opt = parser.parse_args()
    for label in opt.labels:
        collect(label, opt.jobs)
