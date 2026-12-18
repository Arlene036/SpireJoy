"""Re-evaluate actual training pairs by act, including the eight-draw labels."""

import json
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
from v928_eight import OUT, prepare_eight, stable_eight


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


@torch.no_grad()
def audit(control, trial):
    menus, sig = prepare_eight()
    models = []
    for p in (control, trial):
        meta = json.loads((p / "V9/summary.json").read_text())
        actors = weights(p / "V9")
        if (
            not (p / "blend.complete").is_file()
            or meta["actors"] != [digest(f) for f in actors]
            or meta.get("rank_grid_sha256", sig) != sig
        ):
            raise ValueError("incomplete or mismatched actors")
        models.append(read_policy(actors[0])[0].eval())
    report = {}
    ref = json.loads((OUT / "repeats.json").read_text())
    for key, panel in menus.items():
        _, schedule = spec(key)
        remaining = iter(panel)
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
        if next(remaining, None) is not None:
            raise ValueError("surplus menus")
        for role, regimes in by_role.items():
            for label, groups in regimes.items():
                original = ref["batches"][key][role]
                c = groups["overall"]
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
    parser.add_argument("--trial", choices=("28", "29"), default="28")
    version = parser.parse_args().trial
    before = Path("runs/v9" + str(int(version) - 1))
    after = Path("runs/v9" + version)
    torch.set_num_threads(1)
    write(after / "rank-audit.json", audit(before, after))
