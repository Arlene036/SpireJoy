"""Matched greedy evaluation. Summaries only. Local model and panel hashes required."""

import json
from collections import Counter
from pathlib import Path

from delta_report import measure_policy
from horizon_report import paired, paired_mean
from prism_collect import DEV, ROOT, TRAIN
from prism_collect import verify as training_split
from prism_fit import LABELS, validate
from prism_probe import coverage, outside_score
from prism_trial import POLICIES, verify
from prism_views import files
from pulse_reward import Pulse
from v9_collect import ROLES, digest, read
from vector_report import games


def overlap(a, b):
    # Identical reward menus need not imply identical earlier combats or shops.
    out = Counter(runs=1)
    out["same_fights"] = int(a["suffix"] == b["suffix"])
    out["same_cards"] = int(sorted(a["deck"]) == sorted(b["deck"]))
    for x, y in zip(a["picks"], b["picks"]):
        if x[:3] != y[:3]:
            out["different_offers"] = 1
            break
        if x[3] != y[3]:
            out["different_pick"] = 1
            break
    else:
        out[
            "same_picks" if len(a["picks"]) == len(b["picks"]) else "different_length"
        ] = 1
    return out


def matched_paths(role, other, target="prism", root=ROOT, dev=DEV, folders=None):
    if folders is None:
        folders = {k: root / ("eval-" + k) for k in (target, other)}
    counts = Counter()
    for s in dev:
        (a,), (b,) = [read(folders[k] / f"{role}-{s}.gz") for k in (target, other)]
        counts.update(overlap(a, b))
    return counts


def report(
    *,
    root=ROOT,
    dev=DEV,
    tag="prism",
    labels=LABELS,
    policies_to_run=POLICIES,
    validated=validate,
    check=verify,
    menu_files=files,
    observe=None,
    fields=(),
    extra_comparisons=(),
    source_panel=TRAIN,
):
    if source_panel is TRAIN:
        training_split()
    training = {k: validated(k) for k in labels}
    if training[tag]["training"] != training["binary"]["training"]:
        raise ValueError("unmatched sampling")
    fixed = json.loads((root / "choices.json").read_text())
    if fixed["weights"] != {k: digest(p) for k, p in menu_files().items()}:
        raise ValueError("different choices actor")
    ref = json.loads(Path("results/delta.json").read_text())
    roles = {}
    policies = {}
    rows = {}
    folders = {}
    for k in policies_to_run:
        folder, params = check(k)
        folders[k] = folder
        policies[k] = list(map(digest, params))
        rows[k] = {}
        for role in ROLES:
            cohort = roles.setdefault(
                role,
                {
                    "policies": {},
                    "cut": Pulse(role).reference["cut"],
                    "community": ref["roles"][role]["community"],
                },
            )
            start, values = measure_policy(folder, role, dev)
            flags = Counter()
            first_repeat = Counter()
            for row, g in zip(start, games(folder, role, dev), strict=True):
                examples = {}
                seen = outside_score(g, examples)
                if "steady" in examples:
                    first_repeat[examples["steady"][1][0][0]] += 1
                row["redraw"] = float("redraw" in seen)
                flags["redraw_high"] += int(row["high"] and "redraw" in seen)
                flags.update(seen)
                flags["rise_high"] += int(row["high"] and "rise" in seen)
                row["resupplied"] = float("resupplied" in seen)
                row["rise"] = float("rise" in seen)
                row["steady"] = float("steady" in seen)
                flags["steady_high"] += int(row["high"] and "steady" in seen)
                flags["steady_only"] += int("steady" in seen and "rise" not in seen)
            values["ascent"] = flags
            values["first_steady"] = first_repeat
            if observe is not None:
                observe(start, values, role, games(folder, role, dev))
            cohort["policies"][k] = values
            rows[k][role] = start
    if policies["instinct"] != ref["actors"]["instinct"]:
        raise ValueError("changed original actor")
    comparisons = {}
    for target, other in (
        (tag, "binary"),
        (tag, "instinct"),
        *extra_comparisons,
    ):
        a, b = rows[other], rows[target]
        stats = paired(a, b)
        for field in ("rule_return", "resupplied", "rise", "steady", "redraw", *fields):
            stats[field] = paired_mean(a, b, field)
        for role in ROLES:
            stats[role] = {
                "overlap": matched_paths(role, other, target, root, dev, folders)
            }
            for key in ("win", "high"):
                table = [[0, 0], [0, 0]]
                for x, y in zip(a[role], b[role], strict=True):
                    table[x[key]][y[key]] += 1
                stats[role][key] = table
        comparisons[f"{target}_vs_{other}"] = stats
    return {
        "dev": [dev.start, dev.stop - 1],
        "fit_per_role": len(source_panel),
        "training": training,
        "actors": policies,
        "roles": roles,
        "paired": comparisons,
        "fixed": fixed,
        **(
            {"coverage": {k: coverage(k) for k in ROLES}}
            if source_panel is TRAIN
            else {}
        ),
    }


if __name__ == "__main__":
    (ROOT / "report.json").write_text(
        json.dumps(report(), indent=2, allow_nan=False) + "\n"
    )
