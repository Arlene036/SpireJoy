"""Offline checks on fixed inputs and previously simulated alternatives."""

from functools import partial

from compass_probe import collect_probes, diagnostic
from reprise_fit import ARMS, validated
from reprise_trial import ROOT, actors
from v9_collect import PARENT, weights

NAMES = {
    "instinct": "instinct",
    "binary": "paired_win",
    "accord": "accord",
    "rules": "reprise",
}
PAIRS = (
    ("rules", "binary"),
    ("rules", "accord"),
    ("rules", "instinct"),
    ("accord", "binary"),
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

    attach(root=ROOT, actor_fn=actors, arms=ARMS, branches=(("reprise", "rules"),))
