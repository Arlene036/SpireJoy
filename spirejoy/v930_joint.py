"""Decompose paired outcomes into shared wins and differing survival results."""

import json
import math
from collections import Counter
from pathlib import Path

from v9_collect import ROLES
from v928_eight import paired_returns, prepare_eight
from v929_weight import OUT as CONTROL
from v929_weight import weighted_pairs

OUT = Path("runs/v930")


def joint_win_pairs(grid, alpha):
    return weighted_pairs(grid, alpha, joint_wins=True)


def analyze(grids):
    stats = Counter()
    masses = []
    for grid in grids:
        values = paired_returns(grid, 0.8)
        ref = weighted_pairs(grid, 0.8)
        trial = joint_win_pairs(grid, 0.8)
        masses.append(math.fsum(trial.values()))
        stats.update(
            menus=1,
            legal=grid.shape[1],
            original_pairs=len(ref),
            original_mass=math.fsum(ref.values()),
            pairs=len(trial),
            retained=len(set(ref) & set(trial)),
            changed=sum((j, i) in trial for i, j in ref),
            newly_ranked=sum((i, j) not in ref and (j, i) not in ref for i, j in trial),
            ranked=int(bool(trial)),
            covered=len({i for pair in trial for i in pair}),
        )
        for (i, j), weight in ref.items():
            both = grid[:, i, 0] * grid[:, j, 0]
            d = values[:, i] - values[:, j]
            shared = float((both * d).mean())
            other = float(((1 - both) * d).mean())
            if abs(other) > abs(shared) + 1e-12:
                stats["survival_dominant"] += 1
                stats["survival_dominant_mass"] += weight
            if (j, i) in trial:
                stats["reversed_mass"] += weight
            if not both.any():
                stats["no_shared_win"] += 1
            if both.all():
                stats["all_shared_wins"] += 1
        for (i, j), weight in trial.items():
            n = int((grid[:, i, 0] * grid[:, j, 0]).sum())
            if n == 0:
                raise ValueError("ranked without joint wins")
            stats["shared_draws"] += n
            stats["pairs_below_four"] += int(n < 4)
            if n < 4:
                stats["mass_below_four"] += weight
            if grid[:, i, 0].sum() < grid[:, j, 0].sum():
                stats["prefers_fewer_wins"] += 1
                stats["fewer_wins_mass"] += weight
    total = math.fsum(masses)
    if total <= 0:
        raise ValueError("no joint win comparisons")
    stats.update(
        mass=total,
        effective_menus=total**2 / math.fsum(m * m for m in masses),
        max_menu_share=max(masses) / total,
    )
    return dict(stats)


def preflight(menus, fingerprint):
    ref = json.loads((CONTROL / "weights.json").read_text())
    if ref["rank_grid_sha256"] != fingerprint or json.loads(
        (OUT / "repeats.json").read_text()
    ) != json.loads((CONTROL / "repeats.json").read_text()):
        raise ValueError("changed training grid")
    data = {"rank_grid_sha256": fingerprint, "batches": {}}
    for key in ("A", "B"):
        data["batches"][key] = {}
        for role in ROLES:
            c = analyze(g for who, _, g in menus[key] if who == role)
            before = ref["batches"][key][role]
            if (
                c["original_pairs"] != before["weighted_pairs"]
                or c["legal"] != before["legal"]
                or c["menus"] != before["menus"]
                or not math.isclose(c["original_mass"], before["mass"], abs_tol=1e-12)
            ):
                raise ValueError("failed to reproduce continuous weights")
            data["batches"][key][role] = c
    path = OUT / "joint-wins.json"
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError("changed joint-win statistics")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    return data


if __name__ == "__main__":
    print(preflight(*prepare_eight(output=OUT)))
