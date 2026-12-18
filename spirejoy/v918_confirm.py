"""Use fresh action streams only to veto unsupported simulation comparisons."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from v9_collect import ROLES, ROOT, read
from v9_score import fights, score, two_scores
from v92_rank import stable_pairs
from v918_collect import OUT, ROLLS, check_panel, spec


def grids(games, table, role, *, measure=None):
    out = {}
    for game in games[1:]:
        idx, _, rep, option, n = game["fork"]
        g = out.setdefault(idx, np.full((4, n, 2), np.nan))
        if not (0 <= rep < 4 and 0 <= option < n and n == g.shape[1]) or np.isfinite(
            g[rep, option, 0]
        ):
            raise ValueError("invalid or repeated intervention")
        w = int(game["won"])
        mean = (
            two_scores(score(fights(game), table, role), w)[1]
            if measure is None
            else measure(game, table, role)[1]
        )
        g[rep, option] = w, w * mean
    if any(not np.isfinite(x).all() for x in out.values()):
        raise ValueError("incomplete grid")
    return out


def flags(original, fresh, stats):
    """Each original label must beat a tie on four new paired continuations."""
    if (
        original.shape != fresh.shape
        or original.shape[0] != 4
        or not np.isfinite(fresh).all()
    ):
        raise ValueError("unmatched repeat grids")
    labels = stable_pairs(original, 0.8)
    repeated = set(stable_pairs(fresh, 0.8))
    score2 = fresh @ np.array([0.2, 0.8])
    keep = []
    for i, j in labels:
        margin = float((score2[:, i] - score2[:, j]).mean())
        sign = (
            "confirmed" if margin > 1e-10 else "reversed" if margin < -1e-10 else "tied"
        )
        keep.append(sign == "confirmed")
        stats.update(pairs=1, **{sign: 1})
        stats["strictly_reselected"] += int((i, j) in repeated)
        if original[:, [i, j], 0].all():
            stats["original_all_win"] += 1
            stats["original_all_win_" + sign] += 1
            if fresh[:, [i, j], 0].all():
                stats["all_win_twice"] += 1
                stats["all_win_twice_" + sign] += 1
    stats["menus"] += 1
    stats["labeled_menus"] += int(bool(labels))
    stats["retained_menus"] += int(any(keep))
    return keep


def prepare_confirmation(batches, output, rollouts):
    if (
        output != OUT
        or rollouts != ROLLS
        or set(batches) != {"A", "B"}
        or not (OUT / "collected.json").is_file()
    ):
        raise ValueError("expected complete matched confirmation")
    table = json.loads((ROOT / "calibration.json").read_text())
    results, masks = {}, {}
    old_ids, new_ids = set(), set()
    coverage = Counter()
    for key in ("A", "B"):
        starts, schedule = spec(key)
        counts, a, b = check_panel(key, starts, schedule)
        old_ids.update(a)
        new_ids.update(b)
        coverage.update(counts)
        menus = batches[key][1]
        rows = []
        stats = {role: Counter() for role in ROLES}
        for (role, seed), roots in schedule.items():
            name = f"{role}-{seed}.gz"
            old = grids(read(ROLLS / key / "train" / name), table, role)
            fresh = grids(read(OUT / key / name), table, role)
            if list(old) != roots or list(fresh) != roots:
                raise ValueError("missing or reordered menu")
            for index in roots:
                who, row, base = menus[len(rows)]
                if (
                    who != role
                    or row["index"] != index
                    or not np.array_equal(base, old[index])
                ):
                    raise ValueError("confirmation not aligned to original grid")
                rows.append(flags(base, fresh[index], stats[role]))
        if len(rows) != len(menus):
            raise ValueError("missing matched supervision")
        results[key] = stats
        masks[key] = rows
    if (
        old_ids.intersection(new_ids)
        or len(new_ids) != 364
        or dict(coverage) != json.loads((OUT / "collected.json").read_text())
    ):
        raise ValueError("bad confirmation provenance")
    fingerprint = sha256(json.dumps(masks, sort_keys=True).encode()).hexdigest()
    report = {"coverage": coverage, "batches": results, "mask_sha256": fingerprint}
    path = OUT / "confirmation.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("confirmation changed on resume")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    return masks, fingerprint
