"""Post-hoc checks of ranking reliability, policy movement and terminal credit."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from v9_collect import ROLES, ROOT, read
from v9_data import decode, pairs
from v9_score import fights, score


def leave_one_out(d):
    """Predict the remaining sign from three unanimous matched repeats."""
    if len(d) != 4:
        raise ValueError("expected four matched repetitions")
    for i in range(4):
        other = np.delete(d, i)
        for sign in (1, -1):
            if np.all(other * sign > 0) and sign * other.mean() >= 0.1 - 1e-12:
                yield float(sign * other.mean()), float(sign * d[i])


def null_count(deltas):
    """Randomly exchange i and j per repeat. Only the mean count is used."""
    a = np.abs(deltas)
    if not len(a):
        return 0.0
    # Enumerate all 16 sign swaps to obtain the exact expectation for one
    # pair. Summing expectations does not require independent comparisons.
    signs = 2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1) - 1
    d = a[:, None, :] * signs[None, :, :]
    return float((((d > 0).sum(2) >= 3) & (d.mean(2) >= 0.1 - 1e-12)).sum() / 8)


def validate(deltas, blocks):
    """Repetitions and menu pairs from one parent stay in the same cluster."""
    d = np.asarray(deltas).reshape(-1, 4)
    rng = np.random.default_rng(931)
    sums = np.zeros((len(set(blocks)), 6))
    index = {k: i for i, k in enumerate(sorted(set(blocks)))}
    for row, k in zip(d, blocks, strict=True):
        for train, test in leave_one_out(row):
            sums[index[k]] += [1, train, test, test > 0, test == 0, test < 0]
    n, fit, test, yes, ties, no = sums.sum(0)
    out = {
        "comparisons": len(d),
        "eligible": sum(
            int(
                (row > 0).sum() >= 3
                and row.mean() >= 0.1 - 1e-12
                or (row < 0).sum() >= 3
                and row.mean() <= -0.1 + 1e-12
            )
            for row in d
        ),
        "random_sign_expected": null_count(d),
        "parent_count": len(sums),
        "active_parents": int((sums[:, 0] > 0).sum()),
        "heldout_count": int(n),
    }
    if n:
        # Resample complete parents within role. This is a diagnostic conditional
        # on the collected policies, not an independent-training-seed interval.
        boot = sums[rng.integers(len(sums), size=(2000, len(sums)))].sum(1)
        valid = boot[boot[:, 0] > 0]
        out.update(
            fit_mean=fit / n,
            heldout_mean=test / n,
            heldout_better=int(yes),
            heldout_ties=int(ties),
            heldout_worse=int(no),
            heldout_ci=np.quantile(valid[:, 2] / valid[:, 0], [0.025, 0.975]).tolist(),
        )
    return out


def snapshots(p, u, roots, end):
    # Optional retained matrices. Terminal validation needs only .gz files.
    alt = ROOT / "inspection" / f"{u - 1:02d}" / p.name
    file = p if p.with_suffix(".bin.h").exists() else alt
    if not file.with_suffix(".bin.h").exists():
        return {}
    states = np.memmap(
        file.with_suffix(".bin.h"),
        dtype=[("tower", "<u4"), ("h", "<f4", 256)],
        mode="r",
    )
    future = np.cumsum((states["tower"][:end] == 0)[::-1])[::-1] - 1
    data = {}
    for row in decode(file.with_suffix(".bin")):
        i = row["index"]
        if i in roots:
            if row["is_combat"] or row["dtype"] != 10:
                raise ValueError("missing build state")
            # Detach the selected rows from the full underlying byte buffer.
            copy = {
                k: v.copy() if isinstance(v, np.ndarray) else v for k, v in row.items()
            }
            data[i] = (copy, int(future[i]))
    if set(data) != set(roots):
        raise ValueError("incomplete snapshots")
    return data


def movement(rows, u):
    import torch

    from v8_model import pack, read_policy
    from v9_collect import weights

    torch.set_num_threads(2)
    model = read_policy(weights(ROOT / "r0" / f"{u - 1:02d}" / "V9")[0])[0]
    with torch.no_grad():
        for i in range(0, len(rows), 12):
            chunk = rows[i : i + 12]
            z = model.policy(pack([r["row"] for r in chunk]))
            for r, logits in zip(chunk, z.numpy(), strict=True):
                r["after"] = logits[: r["row"]["n_classes"]]


def shift(rows):
    stats = []
    for r in rows:
        old = r["row"]["logits"]
        new = r["after"]
        for i, j in r["rank"]:
            a, b = float(old[i] - old[j]), float(new[i] - new[j])
            stats.append((a, b))
    if not stats:
        return {"menus": len(rows), "ranked_pairs": 0}
    a, b = np.asarray(stats).T
    return {
        "menus": len(rows),
        "ranked_pairs": len(a),
        "before_correct": int((a > 0).sum()),
        "after_correct": int((b > 0).sum()),
        "moved_toward": int((b > a).sum()),
        "mean_gain": float((b - a).mean()),
        "wrong_median_deficit": float(np.median(-a[a < 0])) if (a < 0).any() else None,
        "wrong_median_gain": float(np.median((b - a)[a < 0]))
        if (a < 0).any()
        else None,
        "median_later_build_steps": float(np.median([r["later"] for r in rows])),
        "median_terminal_coefficient": float(
            np.median([0.97 ** r["later"] for r in rows])
        ),
    }


def analyze(n):
    table = json.loads((ROOT / "calibration.json").read_text())
    groups = defaultdict(list)
    states = []
    for u in range(1, n + 1):
        folder = ROOT / "r0" / f"{u - 1:02d}" / ("V9-data" if u > 1 else "initial")
        current = []
        for role in ROLES:
            files = sorted(folder.glob(role + "-*.gz"))
            if len(files) != 8:
                raise ValueError("missing parents")
            for p in files:
                main, *branches = read(p)
                grids = {}
                for g in branches:
                    i, act, rep, a, total = g["fork"]
                    grid = grids.setdefault((i, act), np.full((4, total, 2), np.nan))
                    w = float(g["won"])
                    if not np.isnan(grid[rep, a, 0]):
                        raise ValueError("duplicate observation")
                    grid[rep, a] = w, w * score(fights(g), table, role)["S"]
                snaps = snapshots(p, u, {i for i, _ in grids}, main["end"])
                for (i, act), grid in grids.items():
                    rank = pairs(grid, 0.8)
                    rewards = 0.2 * grid[:, :, 0] + 0.8 * grid[:, :, 1]
                    for x, y in combinations(range(len(rewards[0])), 2):
                        for key in ["all", f"act{act}"] + (
                            ["both_win"] if grid[:, [x, y], 0].all() else []
                        ):
                            groups[role, key].append(
                                (rewards[:, x] - rewards[:, y], p.name)
                            )
                    if snaps:
                        row, later = snaps[i]
                        current.append(
                            {"row": row, "later": later, "act": act, "rank": rank}
                        )
        if current:
            movement(current, u)
            expected = json.loads((folder.parent / "V9" / "summary.json").read_text())[
                "ranking"
            ]
            st = shift(current)
            if (st["ranked_pairs"], st.get("before_correct", 0)) != (
                expected["pairs"],
                expected["correct_before"],
            ):
                raise ValueError("snapshot mismatch against training summary")
            states.extend(current)
    out = {
        role: {
            s: validate(*zip(*groups[role, s], strict=True))
            for s in ["all", "both_win", "act1", "act2", "act3"]
            if groups[role, s]
        }
        for role in ROLES
    }
    out["updates"] = n
    out["movement"] = {
        s: shift([r for r in states if s == "all" or f"act{r['act']}" == s])
        for s in ("all", "act1", "act2", "act3")
    }
    return out


if __name__ == "__main__":
    n = max(i for i in (1, 4) if (ROOT / f"quick-{i}" / "complete").exists())
    report = analyze(n)
    Path("results/v9-stability.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
