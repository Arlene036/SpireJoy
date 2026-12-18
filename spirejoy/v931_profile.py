"""Verify that only the scores of wins changed in both training streams."""

import json
import math
from collections import Counter

import numpy as np

from v9_collect import ROLES
from v928_eight import prepare_eight
from v929_weight import OUT as CONTROL
from v929_weight import describe, weighted_pairs
from v931_chain import OUT, diagnostic


def contrast(old, new):
    if old.shape != new.shape or not np.array_equal(old[:, :, 0], new[:, :, 0]):
        raise ValueError("changed legal options, streams or wins")
    before = weighted_pairs(old, 0.8)
    after = weighted_pairs(new, 0.8)
    if np.any(new[:, :, 1] + 1e-12 < 0.75 * old[:, :, 1]) or np.any(
        new[:, :, 1] > 0.75 * old[:, :, 1] + 0.25 + 1e-12
    ):
        raise ValueError("unexpected chain weight")
    return Counter(
        continuations=old[:, :, 0].size,
        wins=int(old[:, :, 0].sum()),
        score_blend_sum=float(old[:, :, 1].sum()),
        score_chain_sum=float(new[:, :, 1].sum()),
        original_pairs=len(before),
        reversed=sum((j, i) in after for i, j in before),
        changed_scores=int((abs(new[:, :, 1] - old[:, :, 1]) > 1e-12).sum()),
    )


def preflight(menus, fingerprint):
    previous, original = prepare_eight(output=CONTROL)
    if (
        original
        != json.loads((CONTROL / "weights.json").read_text())["rank_grid_sha256"]
    ):
        raise ValueError("changed control scores")
    report = {
        "rank_grid_sha256": fingerprint,
        "control_sha256": original,
        "batches": {},
    }
    for key in ("A", "B"):
        batch = report["batches"][key] = {}
        for role in ROLES:
            stats = Counter()
            rows = []
            for (a, _, old), (b, _, new) in zip(previous[key], menus[key], strict=True):
                if a != b:
                    raise ValueError("misaligned character")
                if a == role:
                    stats.update(contrast(old, new))
                    rows.append(new)
            batch[role] = dict(describe(rows), **stats)
    path = OUT / "weights.json"
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError("changed chain evidence")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    return report


def verify_profile(summary, weights):
    for role in ROLES:
        observed = Counter(summary[role]["first"]) + Counter(summary[role]["second"])
        expected = Counter()
        for b in weights["batches"].values():
            expected.update(b[role])
        if (
            observed["runs"] != expected["continuations"]
            or observed["wins"] != expected["wins"]
        ):
            raise ValueError("incomplete chain profile")
        for key in ("score_chain_sum", "score_blend_sum"):
            if not math.isclose(observed[key], expected[key], abs_tol=1e-9):
                raise ValueError("chain summary and paired rewards disagree")


if __name__ == "__main__":
    report = preflight(*prepare_eight(output=OUT, boss_pool="mean_chain"))
    summary = diagnostic()
    verify_profile(summary, report)
    dest = OUT / "profile.json"
    if dest.exists() and json.loads(dest.read_text()) != summary:
        raise ValueError("changed archive")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temp.replace(dest)
    print("checked both action streams, all parents and legal outcomes")
