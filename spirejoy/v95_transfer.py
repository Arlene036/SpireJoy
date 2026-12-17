"""How strongly do head updates move supported comparisons on disjoint starts?"""

import json
from collections import Counter, defaultdict

import numpy as np

from v9_collect import ROLES, ROOT, digest, weights
from v9_data import load_parent
from v91_collect import OUT as ARCHIVE
from v91_collect import SOURCE
from v92_rank import stable_pairs
from v93_run import BLOCK


def measure(margins):
    """Count sign flips and report per-menu balanced loss, retaining all labels."""
    if not margins:
        return {"pairs": 0, "menus": 0}
    gaps = np.concatenate(margins)
    if gaps.ndim != 2 or gaps.shape[1] != 2 or not np.isfinite(gaps).all():
        raise ValueError("invalid margins")
    before, after = gaps.T
    return {
        "pairs": len(gaps),
        "menus": len(margins),
        "before_correct": int((before > 0).sum()),
        "after_correct": int((after > 0).sum()),
        "flips_to_right": int(((before <= 0) & (after > 0)).sum()),
        "flips_to_wrong": int(((before > 0) & (after <= 0)).sum()),
        "margin_increased": int((after > before).sum()),
        "median_delta": float(np.median(after - before)),
        "loss_before_after": np.mean(
            [np.logaddexp(0, -g).mean(axis=0) for g in margins], axis=0
        ).tolist(),
    }


def audit(
    folder,
    nets,
    fitted,
    *,
    expected_mode="train",
    record=None,
    block=BLOCK,
    boss_pool="peak",
):
    from v8_model import pack

    cfg = json.loads((folder / "config.json").read_text())
    if cfg[0] != expected_mode or cfg[2:4] != list(map(digest, weights(SOURCE))):
        raise ValueError("source mismatch")
    if (
        fitted
        and cfg[4] != list(block)
        or not fitted
        and set(cfg[4]).intersection(block)
    ):
        raise ValueError("parent contamination")
    table = json.loads((ROOT / "calibration.json").read_text())
    stats = defaultdict(list)
    for role, s, indices in cfg[-1]:
        _, rows, _, grids = load_parent(
            (role, s, folder / f"{role}-{s}.gz"), table, boss_pool=boss_pool
        )
        if set(indices) != set(grids) or s not in cfg[4]:
            raise ValueError("changed grid")
        for i, grid in grids.items():
            pairs = stable_pairs(grid, 0.8)
            if not pairs:
                continue
            b = pack([rows[i]])
            z = np.stack([n.policy(b)[0].double().numpy() for n in nets])
            if record is not None:
                record(role, rows[i]["cls_kind"], pairs, z, grid)
            a, c = zip(*pairs, strict=True)
            stats[role].append((z[:, a] - z[:, c]).T)
    return {r: measure(stats[r]) for r in ROLES}


def selected(batch):
    c = Counter(
        build_suffix_draws=len(batch),
        reward_draws=0,
        below_one_percent=0,
        below_one_per_mille=0,
    )
    for row in batch:
        if not row.get("suffix", True) or row["is_combat"]:
            raise ValueError("not an autonomous Build continuation")
        if row["dtype"] != 10:
            continue
        logits = np.asarray(row["logits"], dtype=np.float64)
        p = np.exp(logits - logits.max())
        prob = p[row["a"]] / p.sum()
        c["reward_draws"] += 1
        c["below_one_percent"] += int(prob < 0.01)
        c["below_one_per_mille"] += int(prob < 0.001)
    return c


def retained(folder, checkpoint):
    """Replay the learner draw before filtering by action type and probability."""
    from v9_train import prepare, restore

    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in BLOCK for r in ROLES]
    calibration = json.loads((ROOT / "calibration.json").read_text())
    groups, _, summary = prepare(
        tasks, restore(SOURCE)[0], calibration, BLOCK.start, build_lam=1.0
    )
    actual = json.loads((checkpoint / "summary.json").read_text())
    if summary != actual["training"]:
        raise ValueError("sample mismatch")
    by_role = {r: selected(groups[r, False, True]) for r in ROLES}
    n = sum(c["reward_draws"] for c in by_role.values())
    if actual.get("suffix_temperature", 1) != 1 and n != actual["ppo"]["heated_draws"]:
        raise ValueError("different PPO sample")
    return by_role


if __name__ == "__main__":
    import torch

    from v8_model import read_policy
    from v94_run import CONTROL
    from v95_run import BASE, MODEL, OUT

    torch.set_num_threads(1)
    with torch.no_grad():
        nets = [read_policy(weights(d)[0])[0] for d in (BASE, MODEL)]
        result = {
            "matched_training": audit(CONTROL / "train", nets, True),
            "historical_disjoint": audit(ARCHIVE / "train", nets, False),
        }
    if (
        sum(m["pairs"] for m in result["matched_training"].values())
        != json.loads((MODEL / "summary.json").read_text())["ranking"]["pairs"]
    ):
        raise ValueError("rank pair totals disagree")
    result["ppo_sampling"] = retained(CONTROL, MODEL)
    (OUT / "transfer.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
