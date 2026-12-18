"""Use two matched four-draw blocks for ranking only, never as extra PPO rows."""

import json
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from v9_collect import ROLES, ROOT, read
from v92_rank import stable_pairs
from v918_collect import OUT as EXTRA
from v918_collect import ROLLS, check_panel, spec
from v918_confirm import grids
from v927_blend import measure

OUT = Path("runs/v928")


def paired_returns(grid, alpha):
    """Validate the matched draws shared by the ranking comparisons."""
    if (
        grid.ndim != 3
        or grid.shape[0] != 8
        or grid.shape[2] != 2
        or not np.isfinite(grid).all()
        or not np.isin(grid[:, :, 0], [0, 1]).all()
        or (grid[:, :, 1] < 0).any()
        or (grid[:, :, 1] > grid[:, :, 0]).any()
    ):
        raise ValueError("invalid eight-repeat outcomes")
    return (1 - alpha) * grid[:, :, 0] + alpha * grid[:, :, 1]


def stable_eight(grid, alpha):
    """Apply the 75% vote and 0.10 worst leave-one-out margin to eight draws."""
    r = paired_returns(grid, alpha)
    result = []
    for i, j in permutations(range(r.shape[1]), 2):
        d = r[:, i] - r[:, j]
        if (d > 0).sum() >= 6 and (d.sum() - d.max()) / 7 >= 0.10 - 1e-12:
            result.append((i, j))
    return result


def combine(first, second, stats):
    if first.shape != second.shape:
        raise ValueError("unpaired options")
    grid = np.concatenate([first, second])
    new = set(stable_eight(grid, 0.8))
    old = set(stable_pairs(first, 0.8))
    other = set(stable_pairs(second, 0.8))
    stats.update(
        menus=1,
        options=grid.shape[1],
        original=len(old),
        second=len(other),
        repeated=len(old & other),
        pooled=len(new),
        retained=len(old & new),
        flipped=len({(j, i) for i, j in old} & new),
    )
    for label, pairs in (("original", old), ("pooled", new)):
        stats[label + "_menus"] += int(bool(pairs))
        stats[label + "_options"] += len({k for pair in pairs for k in pair})
    r = grid @ np.array([0.2, 0.8])
    for i, j in sorted(old):
        d = r[:, i] - r[:, j]
        a, b = float(d[:4].mean()), float(d[4:].mean())
        stats["original_gap_sum"] += a
        stats["retest_gap_sum"] += b
        stats["same" if b > 1e-10 else "reversed" if b < -1e-10 else "tied"] += 1
    return grid


def prepare_eight(batches=None, output=OUT, rollouts=ROLLS, *, boss_pool="mean_blend"):
    """Check menu order, actions, actor hashes, draws and original PPO targets."""
    if boss_pool not in ("mean_blend", "mean_chain") or (boss_pool == "mean_chain") != (
        output in (Path("runs/v931"), Path("runs/v932"), Path("runs/v933"))
    ):
        raise ValueError("mismatched treatment and ranking archive")
    observe = measure
    if boss_pool == "mean_chain":
        from v931_chain import measure as observe
    if (
        output
        not in (
            OUT,
            Path("runs/v929"),
            Path("runs/v930"),
            Path("runs/v931"),
            Path("runs/v932"),
            Path("runs/v933"),
        )
        or rollouts != ROLLS
        or (batches is not None and set(batches) != {"A", "B"})
    ):
        raise ValueError("requires frozen matched panels")
    table = json.loads((ROOT / "calibration.json").read_text())
    fingerprint = sha256()
    coverage = Counter()
    original_ids, extra_ids = set(), set()
    combined, stats = {}, {}
    for key in ("A", "B"):
        starts, schedule = spec(key)
        counts, a, b = check_panel(key, starts, schedule)
        coverage.update(counts)
        original_ids.update(a)
        extra_ids.update(b)
        stats[key] = {r: Counter() for r in ROLES}
        rows = combined[key] = []
        menus = batches[key][1] if batches is not None else None
        for (role, seed), roots in schedule.items():
            name = f"{role}-{seed}.gz"
            left, right = [
                grids(read(path / name), table, role, measure=observe)
                for path in (ROLLS / key / "train", EXTRA / key)
            ]
            if list(left) != roots or list(right) != roots:
                raise ValueError("missing or reordered fork")
            for index in roots:
                row = None
                if menus is not None:
                    who, row, base = menus[len(rows)]
                    if (
                        who != role
                        or index != row["index"]
                        or not np.array_equal(base, left[index])
                    ):
                        raise ValueError("original outcomes not aligned")
                grid = combine(left[index], right[index], stats[key][role])
                fingerprint.update(
                    json.dumps([key, role, seed, index, grid.shape]).encode()
                )
                fingerprint.update(grid.astype("<f8", copy=False).tobytes())
                rows.append((role, row, grid))
        if menus is not None and len(rows) != len(menus):
            raise ValueError("missing PPO menu")
    if (
        original_ids & extra_ids
        or len(original_ids) != 364
        or len(extra_ids) != 364
        or dict(coverage) != json.loads((EXTRA / "collected.json").read_text())
    ):
        raise ValueError("invalid draw provenance")
    digest = fingerprint.hexdigest()
    report = {"per_panel": coverage, "batches": stats, "rank_grid_sha256": digest}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "repeats.json"
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError("changed rank data on resume")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    return combined, digest


if __name__ == "__main__":
    print(prepare_eight()[1])
