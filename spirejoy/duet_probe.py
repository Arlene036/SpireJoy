"""Offline checks on fixed inputs and previously simulated alternatives."""

from functools import partial

from compass_probe import collect_probes, diagnostic
from duet_fit import validated
from duet_trial import ROOT, actors
from v9_collect import PARENT, weights

NAMES = {
    "instinct": "instinct",
    "prior_win": "orbit_win",
    "prior": "orbit",
    "binary": "duet_win",
    "rules": "duet",
}
RAW = {"pre_rules": "duet", "pre_binary": "duet_win"}
PAIRS = (
    ("pre_rules", "pre_binary"),
    ("rules", "pre_rules"),
    ("binary", "pre_binary"),
    ("rules", "binary"),
    ("rules", "prior"),
    ("rules", "instinct"),
    ("binary", "prior_win"),
    ("prior", "prior_win"),
    ("rules", "prior_win"),
)


def export_raw():
    """Expose the PPO-only draft views for the frozen-menu ablation."""
    from duet_joint import load
    from switch_fit import restore

    for name, label in RAW.items():
        model, _ = restore()
        model.load_state_dict(load(label, validated(label)["training"])["model"])
        model.export(ROOT / (name + ".e2ew"), False, label + "-ppo", draft=True)


def policies():
    return {
        "parent": weights(PARENT)[0],
        **{name: ROOT / (name + ".e2ew") for name in RAW},
        **{key: actors(name)[-1] for key, name in NAMES.items()},
    }


if __name__ == "__main__":
    export_raw()
    collect_probes(
        ROOT,
        policies(),
        {**NAMES, **{k: v + "-ppo" for k, v in RAW.items()}},
        PAIRS,
        partial(diagnostic, pairs=PAIRS, decompose_pairs=()),
    )
