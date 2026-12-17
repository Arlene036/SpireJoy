"""Matched greedy evaluation. Summaries only. Local model and panel hashes required."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from delta_report import measure_policy
from horizon_report import paired, paired_mean
from pulse_reward import Pulse
from stride_collect import DEV, ROOT, TRAIN, verify_panel
from stride_data import FIT, HOLD
from stride_events import AXES, N_TARGETS, reliability, windows
from stride_fit import LABELS, validate
from stride_trial import POLICIES, verify
from stride_views import files
from v9_collect import ROLES, digest, read


def support(role, starts):
    """Check whether the alternate actions can be distinguished in either stream."""
    boards = []
    ids = []
    for s in starts:
        _, *children = read(ROOT / "train" / f"{role}-{s}.gz")
        for _, block in windows(children, 2):
            if block is not None and block.shape[1] > 1:
                boards.append(block.mean(2)[:, :, :N_TARGETS])
                ids.append(s)
    stats = reliability(boards, ids)
    for j, item in enumerate(stats):
        item["different"] = sum(int(np.ptp(b.mean(0)[:, j]) > 1.0e-8) for b in boards)
        item["nonzero"] = sum(int(b[:, :, j].max() > 0) for b in boards)
    return dict(zip(AXES[:N_TARGETS], stats, strict=True))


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
            read(ROOT / ("eval-" + k) / f"{role}-{s}.gz") for k in ("stride", other)
        ]
        counts.update(overlap(a, b))
    return counts


def report():
    verify_panel(ROOT / "train", TRAIN)
    training = {k: validate(k) for k in LABELS}
    info = training["stride"]["training"]
    if any(d["training"] != info for d in training.values()):
        raise ValueError("different training data")
    fixed = json.loads((ROOT / "choices.json").read_text())
    transfer = json.loads((ROOT / "transfer.json").read_text())
    coverage = json.loads((ROOT / "coverage.json").read_text())
    layers = json.loads((ROOT / "layers.json").read_text())
    stress = json.loads((ROOT / "stress.json").read_text())
    signals = json.loads((ROOT / "signals.json").read_text())
    if (
        fixed["weights"] != {k: digest(p) for k, p in files().items()}
        or transfer["weights"] != {k: v["checkpoint"] for k, v in training.items()}
        or transfer["training"] != info
        or stress["source"] != training["stride"]["checkpoint"]
        or stress["fit_digest"] != info["inputs"]
        or stress["held_digest"] != transfer["held"]["inputs"]
        or stress["stats"]["0"]["scores"] != transfer["scores"]["stride"]
        or any(layers[k] != stress[k] for k in ("source", "fit_digest", "held_digest"))
        or any(
            layers["roles"][k]["norm"] != transfer["scores"]["stride"][k] for k in ROLES
        )
        or coverage["inputs"] != info["inputs"]
        or any(
            coverage["roles"][k]["total"][split]
            != sum(part["counts"][k].get("horizon_" + str(i), 0) for i in (1, 2, 3))
            for split, part in (("fit", info), ("held", transfer["held"]))
            for k in ROLES
        )
        or len(FIT) + len(HOLD) != len(TRAIN)
    ):
        raise ValueError("diagnostics mismatch")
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
            cohort["policies"][k] = values
            rows[k][role] = start
    if policies["instinct"] != ref["actors"]["instinct"]:
        raise ValueError("changed original actor")
    comparisons = {}
    for target, other in (
        ("stride", "binary"),
        ("stride", "joint"),
        ("stride", "instinct"),
        ("joint", "binary"),
    ):
        a, b = rows[other], rows[target]
        stats = paired(a, b)
        stats["rule_return"] = paired_mean(a, b, "rule_return")
        for role in ROLES:
            stats[role] = (
                {"overlap": matched_paths(role, other)} if target == "stride" else {}
            )
            for key in ("win", "high"):
                table = [[0, 0], [0, 0]]
                for x, y in zip(a[role], b[role], strict=True):
                    table[x[key]][y[key]] += 1
                stats[role][key] = table
        comparisons[f"{target}_vs_{other}"] = stats
    return {
        "dev": [DEV.start, DEV.stop - 1],
        "fit_per_role": len(FIT),
        "held_per_role": len(HOLD),
        "training": training,
        "actors": policies,
        "roles": roles,
        "paired": comparisons,
        "fixed": fixed,
        "signals": signals,
        "transfer": transfer,
        "coverage": coverage,
        "layers": layers,
        "stress": stress,
        "support": {
            k: {"fit": support(k, FIT), "held": support(k, HOLD)} for k in ROLES
        },
    }


if __name__ == "__main__":
    (ROOT / "report.json").write_text(
        json.dumps(report(), indent=2, allow_nan=False) + "\n"
    )
