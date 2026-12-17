"""Offline ablation on identical menus and common archived continuations."""

import json
from functools import partial

from compass_probe import collect_probes, diagnostic
from duet_holdout import audit as outcome
from duet_margin import audit as scale
from duet_probe import RAW, export_raw
from duet_probe import policies as source
from pivot_trial import ROOT, actors

NAMES = {
    "instinct": "instinct",
    "prior_win": "duet_win",
    "prior": "duet",
    "binary": "pivot_win",
    "rules": "pivot",
    "locked": "fixed",
    "locked_win": "fixed_win",
}
ARMS = {
    label: (
        "pre_binary" if label in {"binary", "locked_win", "prior_win"} else "pre_rules"
    )
    for label in NAMES
    if label != "instinct"
}
PAIRS = (
    ("pre_rules", "pre_binary"),
    *ARMS.items(),
    ("rules", "binary"),
    ("rules", "prior"),
    ("rules", "instinct"),
    ("binary", "prior_win"),
    ("prior", "prior_win"),
    ("locked", "locked_win"),
    ("locked", "prior"),
    ("locked_win", "prior_win"),
    ("rules", "locked"),
    ("binary", "locked_win"),
)


def policies():
    old = source()
    return {
        **{k: old[k] for k in ("parent", *RAW)},
        **{key: actors(label)[-1] for key, label in NAMES.items()},
    }


if __name__ == "__main__":
    export_raw()
    files = policies()
    collect_probes(
        ROOT,
        files,
        {**NAMES, **{k: v + "-ppo" for k, v in RAW.items()}},
        PAIRS,
        partial(diagnostic, pairs=PAIRS, decompose_pairs=()),
    )
    for name, result in (
        ("holdout", outcome(root=ROOT, files=files, pairs=PAIRS)),
        ("margins", scale(root=ROOT, files=files, arms=ARMS, detail=True)),
    ):
        (ROOT / (name + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
