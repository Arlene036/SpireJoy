"""Offline checks on fixed inputs and previously simulated alternatives."""

from functools import partial

from accord_fit import validated
from accord_trial import ROOT, actors
from compass_probe import collect_probes, diagnostic
from v9_collect import PARENT, weights

NAMES = {
    "instinct": "instinct",
    "old_win": "win",
    "binary": "paired_win",
    "cascade": "cascade",
    "rules": "accord",
}
PAIRS = (
    ("rules", "binary"),
    ("rules", "cascade"),
    ("rules", "instinct"),
    ("binary", "old_win"),
    ("rules", "old_win"),
    ("cascade", "old_win"),
)


def policies():
    return {
        "parent": weights(PARENT)[0],
        **{key: actors(name)[-1] for key, name in NAMES.items()},
    }


if __name__ == "__main__":
    validated()
    collect_probes(
        ROOT,
        policies(),
        NAMES,
        PAIRS,
        partial(diagnostic, pairs=PAIRS, decompose_pairs=()),
    )

    from accord_margin import attach

    attach()
