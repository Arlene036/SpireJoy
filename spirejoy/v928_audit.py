"""Re-evaluate actual training pairs by act, including the eight-draw labels."""

import json
import math
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from v8_model import pack, read_policy
from v9_collect import ROLES, digest, read, weights
from v9_data import decode
from v92_rank import stable_pairs
from v99_draft import classify
from v918_collect import ROLLS, spec
from v921_run import write
from v928_eight import OUT, paired_returns, prepare_eight, stable_eight
from v929_weight import weighted_pairs


def count(stats, selected, kinds, logits, grid):
    """All counts include each menu once, even if it contributes no label."""
    stats.update(
        menus=1,
        options=len(kinds),
        ranked=int(bool(selected)),
        covered=len({v for pair in selected for v in pair}),
    )
    for i, j in selected:
        before, after = logits[:, i] - logits[:, j]
        stats.update(
            pairs=1,
            correct_before=int(before > 0),
            correct_after=int(after > 0),
            to_correct=int(before <= 0 < after),
            to_incorrect=int(after <= 0 < before),
            all_win=int(grid[:, [i, j], 0].all()),
            margin_improved=int(after > before),
        )
        stats[classify(kinds, i, j)] += 1


def weighted_count(stats, kinds, logits, grid, *, shared, reference=None):
    """Compare model ordering and the direction in two four-stream halves."""
    pairs = weighted_pairs(grid, 0.8, joint_wins=shared)
    if reference is not None:
        from v932_focus import leaders, reweight

        pairs = reweight(pairs, reference)
        top = leaders(reference)
    count(stats, pairs, kinds, logits, grid)
    r = paired_returns(grid, 0.8)
    for (i, j), weight in pairs.items():
        before, after = logits[:, i] - logits[:, j]
        if reference is not None and not top.isdisjoint((i, j)):
            stats.update(
                leader_pairs=1,
                leader_mass=weight,
                leader_before=int(before > 0),
                leader_after=int(after > 0),
                leader_improved=int(after > before),
                challenge_before=int(j in top and i not in top and before > 0),
                challenge_after=int(j in top and i not in top and after > 0),
            )
        d = r[:, i] - r[:, j]
        if shared:
            d *= grid[:, i, 0] * grid[:, j, 0]
        first, second = float(d[:4].mean()), float(d[4:].mean())
        if min(abs(first), abs(second)) <= 1e-12:
            result = "split_tie"
        else:
            result = "split_agree" if first * second > 0 else "split_disagree"
        stats[result] += 1
        stats.update(
            mass=weight,
            before_mass=weight * int(before > 0),
            after_mass=weight * int(after > 0),
            improved_mass=weight * int(after > before),
        )


@torch.no_grad()
def audit(control, trial):
    menus, sig = prepare_eight()
    trial_pool = json.loads((trial / "V9/summary.json").read_text())["boss_pool"]
    actual, actual_sig = (
        prepare_eight(output=trial, boss_pool=trial_pool)
        if trial_pool in ("mean_chain", "mean_reuse")
        else (menus, sig)
    )
    expected = {"mean_blend": sig, trial_pool: actual_sig}
    if trial_pool == "mean_reuse":
        from v934_reuse import OUT as reuse_base

        expected["mean_chain"] = json.loads((reuse_base / "weights.json").read_text())[
            "control_sha256"
        ]
    models = []
    for p in (control, trial):
        meta = json.loads((p / "V9/summary.json").read_text())
        actors = weights(p / "V9")
        if (
            not (p / "blend.complete").is_file()
            or meta["actors"] != [digest(f) for f in actors]
            or meta.get("rank_grid_sha256", sig) != expected[meta["boss_pool"]]
        ):
            raise ValueError("incomplete or mismatched actors")
        models.append(read_policy(actors[0])[0].eval())
    report = {}
    ref = json.loads((OUT / "repeats.json").read_text())
    weighted = meta.get("weighted_rank", False)
    shared = meta.get("joint_win_rank", False)
    if weighted:
        file = "joint-wins.json" if shared else "weights.json"
        base = reuse_base if trial_pool == "mean_reuse" else trial
        if meta.get("focus_top"):
            if trial_pool == "mean_chain":
                from v932_focus import CONTROL as base

            focus = json.loads((trial / "focus.json").read_text())
            if focus["rank_grid_sha256"] != actual_sig:
                raise ValueError("changed original leader comparisons")
        data = json.loads((base / file).read_text())
        if data["rank_grid_sha256"] != actual_sig:
            raise ValueError("changed weighted evidence")
    for key, panel in menus.items():
        _, schedule = spec(key)
        remaining = iter(panel)
        observed = iter(actual[key])
        by_role = report[key] = {
            role: defaultdict(lambda: defaultdict(Counter)) for role in ROLES
        }
        for (role, seed), indices in schedule.items():
            path = ROLLS / key / "train" / f"{role}-{seed}.gz"
            acts = {ix: str(act) for act, _, _, _, ix in read(path)[0]["picks"]}
            rows = {
                r["index"]: r
                for r in decode(path.with_suffix(".bin"))
                if r["index"] in indices
            }
            for index in indices:
                who, _, grid = next(remaining)
                who_actual, _, treated = next(observed)
                if who_actual != who or not np.array_equal(
                    grid[:, :, 0], treated[:, :, 0]
                ):
                    raise ValueError("changed actual ranking outcomes")
                r = rows[index]
                if who != role or r["dtype"] != 10 or grid.shape[1] != r["n_classes"]:
                    raise ValueError("mismatched menu")
                batch = pack([r])
                z = np.stack([m.policy(batch)[0].double().numpy() for m in models])
                for label, func, part in (
                    ("original", stable_pairs, grid[:4]),
                    ("pooled", stable_eight, grid),
                ):
                    pairs = func(part, 0.8)
                    for group in ("overall", acts[index]):
                        count(
                            by_role[role][label][group], pairs, r["cls_kind"], z, part
                        )
                if weighted:
                    for group in ("overall", acts[index]):
                        weighted_count(
                            by_role[role]["actual"][group],
                            r["cls_kind"],
                            z,
                            treated,
                            shared=shared,
                            reference=r["logits"] if meta.get("focus_top") else None,
                        )
        if next(remaining, None) is not None or next(observed, None) is not None:
            raise ValueError("surplus menus")
        for role, regimes in by_role.items():
            for label, groups in regimes.items():
                original = ref["batches"][key][role]
                c = groups["overall"]
                if label == "actual":
                    w = data["batches"][key][role]
                    fields = (
                        ("pairs", "ranked", "covered")
                        if shared
                        else ("weighted_pairs", "weighted_menus", "weighted_options")
                    )
                    if (
                        not math.isclose(c["mass"], w["mass"], abs_tol=1e-12)
                        or c["menus"] != w["menus"]
                        or (c["pairs"], c["ranked"], c["covered"])
                        != tuple(w[f] for f in fields)
                    ):
                        raise ValueError("changed actual rank coverage")
                    continue
                for k, v in (
                    ("pairs", label),
                    ("ranked", label + "_menus"),
                    ("covered", label + "_options"),
                    ("menus", "menus"),
                ):
                    if c[k] != original[v]:
                        raise ValueError("rank coverage mismatch")
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--trial",
        choices=("28", "29", "30", "31", "32", "33", "34", "35"),
        default="28",
    )
    version = parser.parse_args().trial
    before = Path("runs/v9" + ("29" if version == "31" else str(int(version) - 1)))
    after = Path("runs/v9" + version)
    torch.set_num_threads(1)
    write(after / "rank-audit.json", audit(before, after))
