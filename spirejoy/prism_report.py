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


def matched_paths(role, other):
    counts = Counter()
    for s in DEV:
        (a,), (b,) = [
            read(ROOT / ("eval-" + k) / f"{role}-{s}.gz") for k in ("prism", other)
        ]
        counts.update(overlap(a, b))
    return counts


def report():
    training_split()
    training = {k: validate(k) for k in LABELS}
    if training["prism"]["training"] != training["binary"]["training"]:
        raise ValueError("unmatched sampling")
    fixed = json.loads((ROOT / "choices.json").read_text())
    if fixed["weights"] != {k: digest(p) for k, p in files().items()}:
        raise ValueError("different choices actor")
    ref = json.loads(Path("results/delta.json").read_text())
    roles = {}
    policies = {}
    rows = {}
    for k in POLICIES:
        folder, params = verify(k)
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
            start, values = measure_policy(folder, role, DEV)
            flags = Counter()
            first_repeat = Counter()
            for row, g in zip(start, games(folder, role, DEV), strict=True):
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
            cohort["policies"][k] = values
            rows[k][role] = start
    if policies["instinct"] != ref["actors"]["instinct"]:
        raise ValueError("changed original actor")
    comparisons = {}
    for target, other in (
        ("prism", "binary"),
        ("prism", "instinct"),
    ):
        a, b = rows[other], rows[target]
        stats = paired(a, b)
        for field in ("rule_return", "resupplied", "rise", "steady", "redraw"):
            stats[field] = paired_mean(a, b, field)
        for role in ROLES:
            stats[role] = (
                {"overlap": matched_paths(role, other)} if target == "prism" else {}
            )
            for key in ("win", "high"):
                table = [[0, 0], [0, 0]]
                for x, y in zip(a[role], b[role], strict=True):
                    table[x[key]][y[key]] += 1
                stats[role][key] = table
        comparisons[f"{target}_vs_{other}"] = stats
    return {
        "dev": [DEV.start, DEV.stop - 1],
        "fit_per_role": len(TRAIN),
        "training": training,
        "actors": policies,
        "roles": roles,
        "paired": comparisons,
        "fixed": fixed,
        "coverage": {k: coverage(k) for k in ROLES},
    }


if __name__ == "__main__":
    (ROOT / "report.json").write_text(
        json.dumps(report(), indent=2, allow_nan=False) + "\n"
    )
