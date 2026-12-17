"""Offline checks on fixed inputs and previously simulated alternatives."""

from functools import partial

from cascade_fit import validated
from cascade_trial import ROOT, actors
from compass_probe import collect_probes, diagnostic
from v9_collect import PARENT, weights

NAMES = {
    "instinct": "instinct",
    "binary": "win",
    "compass": "compass",
    "rules": "cascade",
}
PAIRS = (
    ("rules", "binary"),
    ("rules", "compass"),
    ("rules", "instinct"),
    ("compass", "binary"),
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
