"""Cross frozen Build and Combat exports to localize changes on paired starts."""

import fcntl
import json
from time import monotonic

import numpy as np

from v9_collect import ACTOR, ROLES, ROOT, collect, digest, read, weights
from v95_repeat import check_panel
from v914_cross import PANELS, contrasts
from v914_splits import sensitivity, snapshot
from v921_run import NAME, OUT, PREV, verify, verify_control, write

DEST = OUT / "cross"
ARMS = ("B14C14", "B21C14", "B14C21", "B21C21")
CHANGES = {
    "build_given_C14": (0, 1),
    "build_given_C21": (2, 3),
    "combat_given_B14": (0, 2),
    "combat_given_B21": (1, 3),
    "joint": (0, 3),
}


def summarize(arms, split, reference):
    matrix = np.array([[g[0] for g in arm] for arm in arms], dtype=float)
    paired = contrasts(matrix, versions=("14", "21"))
    stats = {}
    for key, arm in zip(ARMS, matrix, strict=True):
        wins, total = arm.sum(axis=0)
        stats[key] = {
            "wins": int(wins),
            "WM": float(total / len(arm)),
            "M_on_wins": float(total / wins) if wins else None,
        }
    for key, version in [(ARMS[0], "V9.14"), (ARMS[-1], NAME)]:
        ref = reference[version]
        if ref["wins"] != stats[key]["wins"] or not np.isclose(
            ref["mean_per_start"], stats[key]["WM"], rtol=0, atol=1e-10
        ):
            raise ValueError("joint evaluation changed")
    details = {}
    for name, (i, j) in CHANGES.items():
        a, b = arms[i], arms[j]
        details[name] = sensitivity(a, b, split)
        # Separate identical reward transcripts from identical final decks.
        details[name]["same_reward_history"] = sum(
            x[1] == y[1] for x, y in zip(a, b, strict=True)
        )
        details[name]["same_final_deck"] = sum(
            x[2] == y[2] for x, y in zip(a, b, strict=True)
        )
    return {"starts": len(arms[0]), "arms": stats, "paired": paired, "details": details}


def run():
    check_panel()
    verify_control()
    verify()
    starts = [s for _, seeds in PANELS for s in seeds]
    if len(starts) != len(set(starts)) or len(starts) != 96:
        raise ValueError("unexpected validation starts")
    reference = json.loads((OUT / "boss.json").read_text())["evaluation"]
    table = json.loads((ROOT / "calibration.json").read_text())
    arms = {r: [[] for _ in ARMS] for r in ROLES}
    old, new = weights(PREV / "V9"), weights(OUT / "V9")
    exports = [old, [new[0], old[1]], [old[0], new[1]], new]
    for panel, seeds in PANELS:
        folders = [
            PREV / ("eval" if panel == "first" else "repeat/V9.14"),
            DEST / panel / ARMS[1],
            DEST / panel / ARMS[2],
            OUT / ("eval" if panel == "first" else f"repeat/{NAME}"),
        ]
        for i in (0, 3, 1, 2):
            folder, actors = folders[i], exports[i]
            if i in (1, 2):
                collect(folder, actors, seeds, "eval", 4, executable=ACTOR)
            spec = json.loads((folder / "config.json").read_text())
            if spec != ["eval", digest(ACTOR), *map(digest, actors), list(seeds)]:
                raise ValueError("mismatched simulator, policy or panel")
            for role in ROLES:
                for seed in seeds:
                    (game,) = read(folder / f"{role}-{seed}.gz")
                    arms[role][i].append(snapshot(game, table, role))
    return {
        r: summarize(arms[r], len(PANELS[0][1]), reference[r]["policies"])
        for r in ROLES
    }


def main():
    DEST.mkdir(exist_ok=True)
    with (DEST / "lock").open("a") as lock, (OUT / "fit.lock").open("a") as fit:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fit, fcntl.LOCK_SH)
        if not (OUT / "usage.complete").exists():
            raise ValueError("missing frozen comparison")
        if (DEST / "complete").exists():
            return
        start = monotonic()
        write(DEST / "summary.json", run())
        print("elapsed", monotonic() - start, flush=True)
        (DEST / "complete").write_text("ok\n")


if __name__ == "__main__":
    main()
