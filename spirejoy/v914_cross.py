"""Paired 2 x 2 evaluation of two frozen checkpoints. No fitting or selection."""

import fcntl
import json
from time import monotonic

import numpy as np

from v9_collect import ACTOR, PANEL, ROLES, ROOT, collect, digest, read, weights
from v9_score import fights, score, two_scores
from v95_repeat import NEW, check_panel
from v914_run import MODEL, OUT, PREV, verify, verify_control

DEST = OUT / "cross"
PANELS = (("first", PANEL), ("repeat", NEW))
NAMES = ("B13C13", "B14C13", "B13C14", "B14C14")


def contrasts(rows, *, versions=("13", "14")):
    """rows[arm, start, {win, win times two-boss mean}]. Bootstrap paired starts."""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 3 or rows.shape[0] != 4 or rows.shape[2] != 2:
        raise ValueError("four paired policies required")
    if (
        not np.isfinite(rows).all()
        or not np.isin(rows[:, :, 0], [0, 1]).all()
        or (rows[:, :, 1] < 0).any()
        or (rows[:, :, 1] > rows[:, :, 0]).any()
    ):
        raise ValueError("invalid score")
    old, new = versions
    if old == new:
        raise ValueError("two distinct versions required")
    a, b, c, d = rows
    indices = np.random.default_rng(9963).integers(len(a), size=(2000, len(a)))
    result = {}
    for label, samples in {
        f"build_given_C{old}": b - a,
        f"build_given_C{new}": d - c,
        f"combat_given_B{old}": c - a,
        f"combat_given_B{new}": d - b,
        "interaction": d - c - b + a,
        "joint": d - a,
    }.items():
        intervals = np.quantile(samples[indices].mean(1), [0.025, 0.975], axis=0)
        result[label] = {
            key: {
                "delta": float(samples[:, i].mean()),
                "ci95": intervals[:, i].tolist(),
            }
            for i, key in enumerate(("W", "WM"))
        }
    return result


def paths():
    check_panel()
    verify_control()
    verify()
    if not (OUT / "complete").is_file() or not (PREV / "complete").is_file():
        raise ValueError("missing control")
    baseline = json.loads((OUT / "boss.json").read_text())["evaluation"]
    if len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("unpaired panels")
    cache = {k: [] for k in NAMES}
    for panel, seeds in PANELS:
        for label, root, key in (("V9.13", PREV, NAMES[0]), ("V9.14", OUT, NAMES[3])):
            folder = root / "eval" if panel == "first" else root / "repeat" / label
            if json.loads((folder / "config.json").read_text()) != [
                "eval",
                digest(ACTOR),
                *map(digest, weights(root / "V9")),
                list(seeds),
            ]:
                raise ValueError("wrong validation manifest")
            cache[key].extend(
                (r, s, folder / f"{r}-{s}.gz") for s in seeds for r in ROLES
            )
    old, new = weights(PREV / "V9"), weights(MODEL)
    for panel, seeds in PANELS:
        for key, actors in [(NAMES[1], [new[0], old[1]]), (NAMES[2], [old[0], new[1]])]:
            cache[key].extend(
                collect(DEST / panel / key, actors, seeds, "eval", 4, executable=ACTOR)
            )
    return cache, baseline


def evaluate(cache, baseline):
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {}
    for role in ROLES:
        rows = []
        stats = {}
        for key in NAMES:
            paths = [(s, p) for r, s, p in cache[key] if r == role]
            if [s for s, _ in paths] != list(PANEL) + list(NEW):
                raise ValueError("panel mismatch")
            arm = []
            for _, p in paths:
                (g,) = read(p)
                if "fork" in g or "explore" in g or g["start"]:
                    raise ValueError("unexpected intervention")
                w = int(g["won"])
                _, m = two_scores(score(fights(g), table, role), w)
                arm.append([w, w * m])
            rows.append(arm)
            wins, total = np.sum(arm, axis=0)
            stats[key] = {
                "wins": int(wins),
                "WM": float(total / len(arm)),
                "M_on_wins": float(total / wins) if wins else None,
            }
        for key, name in [(NAMES[0], "V9.13"), (NAMES[3], "V9.14")]:
            expected = baseline[role]["policies"][name]
            if stats[key]["wins"] != expected["wins"] or not np.isclose(
                stats[key]["WM"], expected["mean_per_start"]
            ):
                raise ValueError("reference mismatch")
        result[role] = {
            "starts": len(rows[0]),
            "arms": stats,
            "paired": contrasts(rows),
        }
    return result


def main():
    DEST.mkdir(exist_ok=True)
    with (DEST / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (DEST / "complete").exists():
            return
        start = monotonic()
        data = evaluate(*paths())
        (DEST / "summary.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        print("elapsed", monotonic() - start)
        (DEST / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
