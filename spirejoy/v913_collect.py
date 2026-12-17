"""Repeat both training panels with a smooth log tail on autonomous rewards."""

import fcntl
import json
import shutil
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from v9_collect import ROLES, collect, digest, read, weights
from v9_data import decode
from v91_collect import SOURCE, streams, verify
from v96_run import compare
from v97_collect import SIM as ORIGINAL
from v98_run import BLOCK
from v910_collect import FIRST, SECOND
from v910_collect import OUT as OLD_B

OUT = Path("runs/v913")
SIM = OUT / "build/release/examples/v9"
MODE = "tail4_all"
PANELS = [("A", FIRST, BLOCK), ("B", OLD_B, SECOND)]


def probabilities(z):
    x = np.asarray(z, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def sampled(z, u, *, tail):
    """Reconstruct the actual action RNG draw, independently of the policy code."""
    warm = np.asarray(z, dtype=np.float32) * 0.25
    if tail:
        d = warm.max() - warm
        warm = -np.minimum(d, 2.0) - np.log1p(np.maximum(d - 2.0, 0.0))
    cdf = probabilities(warm).cumsum()
    return min(len(cdf) - 1, int(cdf.searchsorted(u, side="right")))


def replay(file, role, seed, games, *, tail):
    rows = {r["index"]: r for r in decode(file.with_suffix(".bin")) if r["dtype"] == 10}
    base = seed ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    source = streams(base ^ 0x41ED7AC5)
    stats = Counter()
    for g in games[1:]:
        if g.get("suffix_law") != ("tail4" if tail else None):
            raise ValueError("wrong collection policy")
        if g["fork"][3] == 0:
            stream = next(source)
        rng = streams(stream)
        offset = g["start"]
        cold = 0
        for _, _, _, choice, i in g["picks"]:
            if not offset <= i < g["end"] or rows[i]["a"] != choice:
                raise ValueError("choice index mismatch")
            while offset <= i:
                u = (next(rng) >> 11) / 2**53
                offset += 1
            z = rows[i]["logits"]
            if sampled(z, u, tail=tail) != choice:
                raise ValueError(f"draw replay mismatch at {i}")
            cold += int(probabilities(z)[choice] < 0.001)
            stats["checked"] += 1
            stats["law_sensitive"] += int(sampled(z, u, tail=not tail) != choice)
        if g["explore"] != [4, [len(g["picks"]), cold]]:
            raise ValueError("frequency discrepancy")
    return stats


def reference(folder, block):
    cfg = json.loads((folder / "train/config.json").read_text())
    if cfg[:5] != [
        "explore4_all",
        digest(ORIGINAL),
        *map(digest, weights(SOURCE)),
        list(block),
    ]:
        raise ValueError("wrong reference")
    lookup = {(r, s): indices for r, s, indices in cfg[5]}
    if set(lookup) != {(r, s) for s in block for r in ROLES}:
        raise ValueError("inconsistent treatment schedule")
    return lookup


def check(folder, block, tasks, menus):
    originals = {(r, s): read(folder / "train" / f.name) for r, s, f in tasks}
    verify(tasks, {k: g[0] for k, g in originals.items()}, menus)
    result = {r: Counter() for r in ROLES}
    for r, s, f in tasks:
        a = originals[r, s]
        b = read(f)
        for x, y in zip(a[1:], b[1:], strict=True):
            result[r].update(compare(x, y))
            result[r].update(
                old_decisions=x["explore"][1][0], old_rare=x["explore"][1][1]
            )
        result[r].update(replay(f, r, s, b, tail=True))
    if len(tasks) != 2 * len(block) or any(
        stats["checked"] != stats["decisions"] for stats in result.values()
    ):
        raise ValueError("incomplete panel")
    return result


def gather():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "collect.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(OUT).free < 20 * 1024**3:
            raise OSError("low disk")
        for key, folder, block in PANELS:
            trial = OUT / key
            marker = trial / "collected.json"
            menus = reference(folder, block)
            start = monotonic()
            tasks = collect(
                trial / "train",
                weights(SOURCE),
                block,
                MODE,
                4,
                menus=menus,
                executable=SIM,
            )
            stats = check(folder, block, tasks, menus)
            data = {
                "reference": digest(folder / "train/config.json"),
                "config": digest(trial / "train/config.json"),
                "coverage": stats,
            }
            if marker.exists():
                if not data.items() <= json.loads(marker.read_text()).items():
                    raise ValueError("collection mismatch")
            else:
                data["seconds"] = monotonic() - start
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n")
                tmp.replace(marker)
            print("verified", key, stats, flush=True)


if __name__ == "__main__":
    gather()
