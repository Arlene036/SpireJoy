"""Probe label stability and transfer without feeding validation data to PPO."""

from collections import Counter
from statistics import mean

import numpy as np

from match_rank import cache, discovery, guards, optimize
from match_trial import CONFIRM, RANK, ROOT
from pulse_fit import ARMS
from pulse_reward import Pulse
from v9_collect import PARENT, ROLES, digest, read, train_starts, weights
from v9_data import pairs
from vector_pilot import inputs
from video_rules_audit import check_manifest


def confirmation_grid(original, check, rule):
    """Check the original full trajectory, intervention keys and fresh streams."""
    if original[0] != check[0]:
        raise ValueError("natural path changed")
    menu = {}
    for g in original[1:]:
        i, act, _, _, n = g["fork"]
        if (act, n) != menu.setdefault(i, (act, n)):
            raise ValueError("menu mismatch")
    out = {i: np.full((2, n, 2), np.nan) for i, (_, n) in menu.items()}
    for g in check[1:]:
        i, act, r, a, n = g["fork"]
        if (
            menu.get(i) != (act, n)
            or r not in (4, 5)
            or a < 0
            or a >= n
            or np.isfinite(out[i][r - 4, a, 0])
        ):
            raise ValueError("invalid confirmation intervention")
        out[i][r - 4, a] = g["won"], rule.target(g)
    if any(not np.isfinite(y).all() for y in out.values()):
        raise ValueError("incomplete confirmation")
    return out


def confirmations():
    manifest = check_manifest(CONFIRM, "confirm", train_starts(0, 0))
    if manifest[1:] != [digest(f) for f in weights(PARENT)]:
        raise ValueError("wrong confirmation checkpoint")
    result = {}
    for role, start, path in inputs():
        grids = confirmation_grid(read(path), read(CONFIRM / path.name), Pulse(role))
        result.update({(role, start, i): v for i, v in grids.items()})
    return manifest, result


def summarize(group, alpha):
    """Use a single orientation per ordered discovery pair, never reselect it."""
    d = Counter()
    before, after, gaps = [], [], []
    strata = {}
    for y, fresh, old, new in group:
        u = y @ np.array([1 - alpha, alpha])
        v = fresh @ np.array([1 - alpha, alpha])
        d["menus"] += 1
        selected = pairs(y, alpha)
        d["informative"] += bool(selected)
        for a, b in selected:
            d["pairs"] += 1
            before.append(float((u[:, a] - u[:, b]).mean()))
            after.append(float((v[:, a] - v[:, b]).mean()))
            d["replicated"] += int(after[-1] > 0)
            d["tied"] += int(after[-1] == 0)
            d["reversed"] += int(after[-1] < 0)
            # Separate the cases where every discovery continuation wins.
            # A difference there is driven solely by the experience score.
            wins = y[:, [a, b], 0]
            if wins.all():
                subset = "all_won"
            elif wins[:, 0].sum() == wins[:, 1].sum():
                subset = "same_win_count"
            else:
                subset = "different_win_count"
            bucket = strata.setdefault(subset, Counter())
            bucket["pairs"] += 1
            bucket["positive"] += int(after[-1] > 0)
            bucket["negative"] += int(after[-1] < 0)
            bucket["tied"] += int(after[-1] == 0)
            both = (fresh[:, a, 0] == 1) & (fresh[:, b, 0] == 1)
            diff = fresh[both, a, 1] - fresh[both, b, 1]
            bucket["paired_wins"] += len(diff)
            bucket["higher_style"] += int((diff > 0).sum())
            bucket["lower_style"] += int((diff < 0).sum())
            d["pre_correct"] += int(old[a] > old[b])
            d["post_correct"] += int(new[a] > new[b])
            d["gap_up"] += int(new[a] - new[b] > old[a] - old[b])
        x, z = int(np.argmax(old)), int(np.argmax(new))
        if x != z:
            d["changed"] += 1
            diff = float((v[:, z] - v[:, x]).mean())
            d["better"] += int(diff > 0)
            d["worse"] += int(diff < 0)
            d["unchanged_value"] += int(diff == 0)
            gaps.append(diff)
    return {
        "counts": dict(d),
        "by_discovery_wins": strata,
        "mean_discovery_gap": mean(before) if before else None,
        "mean_confirmation_gap": mean(after) if after else None,
        "confirmation_delta_on_changed": mean(gaps) if gaps else None,
        "confirmation_delta_per_menu": sum(gaps) / len(group),
    }


def probe():
    import torch

    from v8_fork_replay import predict
    from v8_model import read_policy

    torch.set_num_threads(1)
    manifest, fresh = confirmations()
    rows = list(discovery())
    if {(k, s, r["index"]) for k, s, r, _ in rows} != set(fresh):
        raise ValueError("changed roots")
    result = {"manifest": manifest}
    for arm, alpha in ARMS.items():
        nets = {
            key: read_policy(weights(folder / arm)[0])[0].eval()
            for key, folder in [("pre", ROOT), ("post", RANK)]
        }
        predict(nets, [r for _, _, r, _ in rows])
        result[arm] = {}
        for role in ROLES:
            group = [
                (
                    y,
                    fresh[k, s, r["index"]],
                    np.log(np.clip(r["pre_p"], 1e-100, 1)),
                    np.log(np.clip(r["post_p"], 1e-100, 1)),
                )
                for k, s, r, y in rows
                if role == k
            ]
            result[arm][role] = summarize(group, alpha)
    return result


def crosscheck():
    """Four folds split by game start, both roles in the same fold.

    Each fit resets to V8-B before any training on these 47 screens. Only
    use guard states from a disjoint sweep. Keep the confirmation split out.
    """
    import torch

    from v9_train import restore

    torch.set_num_threads(1)
    torch.manual_seed(96731)
    alpha = ARMS["pulse"]
    records = list(discovery())
    anchors = guards()
    result = []
    for fold in range(4):
        train = [r for r in records if r[1] % 4 != fold]
        test = [r for r in records if r[1] % 4 == fold]
        if {r[1] for r in train} & {r[1] for r in test}:
            raise ValueError("overlapping starts")
        model, _ = restore(PARENT)
        model.eval()
        forward, base, _ = cache(model, [r[2] for r in test])
        end_head = {}
        info = optimize(model, train, anchors, alpha, end_head=end_head)
        with torch.no_grad():
            updated = forward()
            model.base.head_ooc.load_state_dict(end_head)
            last = forward()
        fold_counts = Counter()
        for i, (_, _, _, y) in enumerate(test):
            fold_counts["menus"] += 1
            fold_counts["changed"] += int(updated[i].argmax() != base[i].argmax())
            for a, b in pairs(y, alpha):
                fold_counts["pairs"] += 1
                fold_counts["pre_correct"] += int(base[i, a] > base[i, b])
                fold_counts["post_correct"] += int(updated[i, a] > updated[i, b])
                fold_counts["last_correct"] += int(last[i, a] > last[i, b])
                fold_counts["gap_up"] += int(
                    updated[i, a] - updated[i, b] > base[i, a] - base[i, b]
                )
        result.append(
            {
                "fold": fold,
                "train_pairs": info["pairs"],
                "train_correct": info["selected"]["preferred"],
                "train_pre_correct": info["initial"]["preferred"],
                "train_last_correct": info["end"]["preferred"],
                "selected_step": info["selected"]["step"],
                "last_tv": info["end"]["tv"],
                "held_out": dict(fold_counts),
            }
        )
    return result
