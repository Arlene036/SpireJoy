"""Post-fit sensitivity of the frozen two-export comparison to individual starts."""

import json
from pathlib import Path

import numpy as np

from v9_collect import ACTOR, ROLES, ROOT, digest, read, weights
from v9_score import fights, score, two_scores
from v914_cross import DEST, MODEL, NAMES, OUT, PANELS, PREV, contrasts

CHANGES = {
    "joint": (0, 3),
    "build_given_C13": (0, 1),
    "build_given_C14": (2, 3),
    "combat_given_B13": (0, 2),
    "combat_given_B14": (1, 3),
}


def snapshot(game, table, role):
    if "fork" in game or "explore" in game or game["start"]:
        raise ValueError("expected a natural game")
    win = int(game["won"])
    _, wm = two_scores(score(fights(game), table, role), win)
    # Ignore the position in the longer decision trace, which counts combat actions.
    return (win, wm), [row[:4] for row in game["picks"]], sorted(game["deck"])


def sensitivity(before, after, split):
    if len(before) != len(after) or not 0 < split < len(after):
        raise ValueError("unpaired starts")
    delta = np.array([b[0][1] - a[0][1] for a, b in zip(before, after, strict=True)])
    same = np.array([a[1:] == b[1:] for a, b in zip(before, after, strict=True)])
    loo = (delta.sum() - delta) / (len(delta) - 1)
    return {
        "first_WM_delta": float(delta[:split].mean()),
        "repeat_WM_delta": float(delta[split:].mean()),
        "higher": int((delta > 0).sum()),
        "lower": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "leave_one_out_range": [float(loo.min()), float(loo.max())],
        "same_rewards_and_end_deck": int(same.sum()),
        "wm_changed_with_same_rewards_and_end_deck": int((same & (delta != 0)).sum()),
    }


def run():
    if not (DEST / "complete").is_file():
        raise ValueError("wait for the main comparison")
    main = json.loads((DEST / "summary.json").read_text())
    table = json.loads((ROOT / "calibration.json").read_text())
    old, new = weights(PREV / "V9"), weights(MODEL)
    out = {}
    for role in ROLES:
        arms = [[] for _ in NAMES]
        for panel, seeds in PANELS:
            folders = [
                PREV / ("eval" if panel == "first" else "repeat/V9.13"),
                DEST / panel / NAMES[1],
                DEST / panel / NAMES[2],
                OUT / ("eval" if panel == "first" else "repeat/V9.14"),
            ]
            actor_pairs = [old, [new[0], old[1]], [old[0], new[1]], new]
            for arm, folder, actors in zip(arms, folders, actor_pairs, strict=True):
                spec = json.loads((folder / "config.json").read_text())
                if spec != ["eval", digest(ACTOR), *map(digest, actors), list(seeds)]:
                    raise ValueError("inconsistent evaluation")
                for s in seeds:
                    (game,) = read(folder / f"{role}-{s}.gz")
                    arm.append(snapshot(game, table, role))
        if contrasts([[g[0] for g in arm] for arm in arms]) != main[role]["paired"]:
            raise ValueError("pooled comparison changed")
        out[role] = {
            label: sensitivity(arms[i], arms[j], len(PANELS[0][1]))
            for label, (i, j) in CHANGES.items()
        }
    return out


if __name__ == "__main__":
    Path(DEST / "splits.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
