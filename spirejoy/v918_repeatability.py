"""Post-fit comparison of paired fork returns. Resample whole game seeds."""

import json
from collections import Counter

import numpy as np

from v918_confirm import OUT, ROLLS, ROOT, grids, read, spec, stable_pairs


def summarize(clusters, draws=10000):
    # Each row contains all labels from both characters sharing a game seed.
    x = np.array(clusters, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 4
        or len(x) < 2
        or (x[:, 0] < 0).any()
        or not np.isfinite(x).all()
        or x[:, 0].sum() == 0
    ):
        raise ValueError("expected nonempty groups of paired labels")
    rng = np.random.default_rng(918)
    sample = x[rng.integers(0, len(x), size=(draws, len(x)))].sum(1)
    sample = sample[sample[:, 0] > 0]
    ratios = sample[:, 1:] / sample[:, :1]
    sums = x.sum(0)
    result = {
        "seed_groups": len(x),
        "nonempty_groups": int((x[:, 0] > 0).sum()),
        "pairs": int(sums[0]),
        "valid_resamples": len(sample),
    }
    for i, key in enumerate(
        ("original_delta_R", "repeat_delta_R", "repeat_positive_fraction")
    ):
        result[key] = float(sums[i + 1] / sums[0])
        result[key + "_95"] = np.quantile(ratios[:, i], [0.025, 0.975]).tolist()
    return result


def audit():
    if not (OUT / "usage.complete").exists():
        raise ValueError("requires a frozen trial")
    calibration = json.loads((ROOT / "calibration.json").read_text())
    report = json.loads((OUT / "confirmation.json").read_text())
    tally = Counter()
    groups = {}
    for key in ("A", "B"):
        starts, schedule = spec(key)
        if set(groups).intersection(starts):
            raise ValueError("overlapping seed groups")
        groups.update({s: np.zeros(4) for s in starts})
        for role, seed in schedule:
            f = f"{role}-{seed}.gz"
            old = grids(read(ROLLS / key / "train" / f), calibration, role)
            fresh = grids(read(OUT / key / f), calibration, role)
            if list(old) != list(fresh) or list(old) != schedule[role, seed]:
                raise ValueError("unexpected menu order")
            for k, grid in old.items():
                for i, j in stable_pairs(grid, 0.8):
                    a, b = [
                        float((panel[:, i] - panel[:, j]).mean(axis=0) @ [0.2, 0.8])
                        for panel in (grid, fresh[k])
                    ]
                    groups[seed] += [1, a, b, int(b > 1e-10)]
        for role in report["batches"][key].values():
            tally.update(role)
    result = summarize(list(groups.values()))
    if (
        len(groups) != 16
        or result["pairs"] != tally["pairs"]
        or round(result["repeat_positive_fraction"] * result["pairs"])
        != tally["confirmed"]
    ):
        raise ValueError("confirmation audit mismatch")
    return result


if __name__ == "__main__":
    path = OUT / "repeatability.json"
    content = audit()
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    print(content)
