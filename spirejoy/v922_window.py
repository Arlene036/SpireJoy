"""Compare two observation windows on identical logs, without reading card identities."""

import json
from collections import Counter

import numpy as np

from v9_collect import PARENT, ROLES, ROOT, read
from v9_eval import paired
from v9_score import fights, score, two_scores
from v91_run import local_panel
from v92_rank import stable_pairs
from v95_repeat import DEST
from v96_repeat import existing
from v98_run import REFERENCE
from v910_collect import BLOCK, SECOND
from v913_collect import OUT as ROLLS
from v914_run import OUT as CONTROL


def measure(game, table, role, counts):
    """Use identical calibration and keep score changes distinct from policy changes."""
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    counts["wins"] += 1
    old, full = fights(game), fights(game, k=None)
    before, after = [
        two_scores(score(rows, table, role), True)[1] for rows in (old, full)
    ]
    if after < before or (max(x["turns"] for x in full) <= 8 and old != full):
        raise ValueError("inconsistent score windows")
    counts.update(
        score8_sum=before,
        score_full_sum=after,
        increased=int(after > before),
        max8=int(before == 1),
        max_full=int(after == 1),
        encounters=len(full),
        turns=sum(x["turns"] for x in full),
        late_encounters=sum(x["turns"] > 8 for x in full),
        extra_turns=sum(max(0, x["turns"] - 8) for x in full),
    )
    return before, after


def training(table, *, observe=measure, pair_keys=("pairs8", "pairs_full")):
    result = {}
    for label, seeds in (("A", BLOCK), ("B", SECOND)):
        result[label] = {}
        for role in ROLES:
            parents, suffixes, comparisons = Counter(), Counter(), Counter()
            for seed in seeds:
                parent, *branches = read(ROLLS / label / "train" / f"{role}-{seed}.gz")
                observe(parent, table, role, parents)
                grids = {}
                for game in branches:
                    ix, _, rep, choice, n = game["fork"]
                    grid = grids.setdefault(ix, np.full((2, 4, n, 2), np.nan))
                    if grid.shape[2] != n or np.isfinite(grid[0, rep, choice, 0]):
                        raise ValueError("inconsistent or repeated intervention")
                    grid[:, rep, choice, 0] = int(game["won"])
                    grid[:, rep, choice, 1] = observe(game, table, role, suffixes)
                for grid in grids.values():
                    if not np.isfinite(grid).all():
                        raise ValueError("missing branch")
                    a, b = [set(stable_pairs(x, 0.8)) for x in grid]
                    comparisons.update(
                        menus=1,
                        options=grid.shape[2],
                        **{pair_keys[0]: len(a), pair_keys[1]: len(b)},
                        retained=len(a & b),
                        reversed=sum((j, i) in b for i, j in a),
                    )
            result[label][role] = {
                "parents": parents,
                "suffixes": suffixes,
                "comparisons": comparisons,
            }
    return result


def validation(out, name, table):
    """Report fixed-window and all-turn scores for every policy, plus duration."""
    specs = {
        "V8-B": (PARENT, REFERENCE / "reference/V8-B", DEST / "V8-B"),
        "V9.14": (CONTROL / "V9", CONTROL / "eval", CONTROL / "repeat/V9.14"),
        name: (out / "V9", out / "eval", out / "repeat" / name),
    }
    ref = json.loads((out / "boss.json").read_text())["evaluation"]
    result = {}
    for role in ROLES:
        stats, scores = {}, {}
        starts = None
        for policy, (model, first, second) in specs.items():
            tasks = local_panel(model, first) + existing(second, model)
            ids = [s for r, s, _ in tasks if r == role]
            if (
                len(ids) != 96
                or len(set(ids)) != 96
                or (starts is not None and ids != starts)
            ):
                raise ValueError("different starts")
            starts = ids
            c = Counter()
            rows = []
            for r, _, path in tasks:
                if r != role:
                    continue
                (g,) = read(path)
                if "fork" in g or "explore" in g or g["start"]:
                    raise ValueError("expected only natural starts")
                _, full = measure(g, table, role, c)
                rows.append([int(g["won"]), full, len(g["deck"])])
            base = ref[role]["policies"][policy]
            if c["wins"] != base["wins"] or not np.isclose(
                c["score8_sum"], base["mean_sum"]
            ):
                raise ValueError("reference window mismatch")
            stats[policy] = dict(
                c,
                full_per_start=c["score_full_sum"] / c["runs"],
                full_on_wins=c["score_full_sum"] / max(1, c["wins"]),
                turns_per_encounter=c["turns"] / max(1, c["encounters"]),
            )
            scores[policy] = np.asarray(rows)
        before, after = scores["V9.14"], scores[name]
        common = (before[:, 0] == 1) & (after[:, 0] == 1)
        diff = (after - before)[common, 1]
        ci = paired(after, before)
        result[role] = {
            "policies": stats,
            "delta_full_per_start_95": ci["J"],
            "delta_full_on_wins_95": ci["S_win"],
            "common_wins": len(diff),
            "common_delta_full": float(diff.mean()) if len(diff) else None,
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            training(json.loads((ROOT / "calibration.json").read_text())), indent=2
        )
    )
