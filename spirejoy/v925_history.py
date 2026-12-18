"""Observe earlier fights with a separate actor and verify frozen trajectory parity."""

import argparse
import fcntl
import gzip
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from v9_collect import PANEL, ROLES, digest, read, weights
from v9_score import raw
from v923_effect import evidence

OUT = Path("runs/v925")
SIM = OUT / "build/release/examples/v9"
REF = Path("runs/v922")
ORIGINAL = Path("runs/v913")


def verify(old, extended):
    """The observer must not change any recorded decision or late fight."""
    if len(old) != len(extended):
        raise ValueError("mismatched trajectory count")
    for a, b in zip(old, extended, strict=True):
        if a != {k: v for k, v in b.items() if k != "earlier"} or "earlier" not in b:
            raise ValueError("trajectory changed")
        if set(b["earlier"]).intersection(b["bosses"]):
            raise ValueError("overlapping encounters")
        for encounter in b["earlier"].values():
            act, _, first = encounter["earlier"]
            if not 1 <= act <= 3 or not 0 <= first < b["end"]:
                raise ValueError("invalid fight metadata")


def summarize(games):
    result = Counter()
    for game in games:
        group = "branch" if "fork" in game else "natural"
        result[group + "_runs"] += 1
        if not game["won"]:
            continue
        result[group + "_wins"] += 1
        for area in ("earlier", "bosses"):
            prefix = group + "_" + area + "_"
            channels = Counter()
            for fight in game[area].values():
                if area == "earlier" and fight["earlier"][2] < game["start"]:
                    # Shared prefix cannot reveal a benefit of the intervention.
                    result[prefix + "prefix_excluded"] += 1
                    continue
                result[prefix + "observed"] += 1
                try:
                    trace = raw(fight, k=None, detail=True)
                except ValueError as exc:
                    result[prefix + "unknown_" + str(exc)] += 1
                    continue
                r = evidence(fight, trace)
                result[prefix + "verified"] += 1
                result[prefix + "interaction_fights"] += int(r["peak"] > 0)
                channels.update(r["observed"])
            for k, n in channels.items():
                result[prefix + k + "_runs"] += 1
                result[prefix + k + "_events"] += n
    return result


def jobs(mode):
    from v95_repeat import NEW

    if mode == "eval":
        actors = weights(REF / "V9")
        if not (REF / "windows.complete").is_file():
            raise ValueError("model evaluation not sealed")
        for folder, seeds in [(REF / "eval", PANEL), (REF / "repeat/V9.22", NEW)]:
            cfg = json.loads((folder / "config.json").read_text())
            if cfg[0] != "eval" or cfg[2:] != [*map(digest, actors), list(seeds)]:
                raise ValueError("unexpected panel")
            for seed in seeds:
                for role in ROLES:
                    yield actors, role, seed, folder, None
    elif mode == "pilot":
        actors = weights(Path("runs/v9/r0/03/V9"))
        folder = ORIGINAL / "A/train"
        mode, _, build, combat, seeds, menus = json.loads(
            (folder / "config.json").read_text()
        )
        if (
            mode != "tail4_all"
            or [build, combat] != list(map(digest, actors))
            or len(seeds) != 8
        ):
            raise ValueError("different rollout source")
        # A predeclared prefix of the existing collection, without any card lookup.
        schedule = {(r, s): v for r, s, v in menus}
        for seed in seeds[:2]:
            for role in ROLES:
                yield actors, role, seed, folder, schedule[role, seed]
    else:
        raise ValueError("unknown panel")


def replay(task, root, signature):
    start = monotonic()
    actors, role, seed, folder, menu = task
    orig = folder / f"{role}-{seed}.gz"
    dest = root / orig.name
    expected = read(orig)
    if not dest.exists():
        if shutil.disk_usage(root).free < 10 * 1024**3:
            raise OSError("insufficient space")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp) / "rows.bin"
            command = [SIM, *actors, role, str(seed)]
            if menu is None:
                command.extend(["eval_evidence", "-"])
            else:
                command.extend(["tail4_evidence", target, json.dumps(menu)])
            run = subprocess.run(command, stdout=subprocess.PIPE, check=True)
            if menu is not None:
                for suffix in (".bin", ".bin.h"):
                    if digest(target.with_suffix(suffix)) != digest(
                        orig.with_suffix(suffix)
                    ):
                        raise ValueError("changed policy or critic inputs")
            data = [json.loads(x) for x in run.stdout.splitlines()]
            verify(expected, data)
            if digest(SIM) != signature:
                raise ValueError("collector changed")
            staged = Path(tmp) / "out.gz"
            with gzip.open(staged, "wb", compresslevel=2) as f:
                f.write(run.stdout)
            staged.replace(dest)
    data = read(dest)
    verify(expected, data)
    counts = summarize(data)
    print(role, seed, len(data), round(monotonic() - start, 1), flush=True)
    return role, counts


def run(mode):
    root = OUT / mode
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = list(jobs(mode))
        signature = digest(SIM)
        cfg = {
            "mode": mode,
            "collector": signature,
            "actors": list(map(digest, tasks[0][0])),
            "starts": [(role, seed) for _, role, seed, _, _ in tasks],
        }
        path = root / "config.json"
        text = json.dumps(cfg)
        if path.exists() and path.read_text() != text:
            raise ValueError("changed schedule")
        path.write_text(text)
        result = {r: Counter() for r in ROLES}
        with ThreadPoolExecutor(2) as pool:
            for role, counts in pool.map(
                lambda task: replay(task, root, signature), tasks
            ):
                result[role].update(counts)
        tmp = root / "summary.tmp"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(root / "summary.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["pilot", "eval"])
    run(cli.parse_args().mode)
