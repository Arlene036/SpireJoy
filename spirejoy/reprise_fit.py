"""Change only the terminal utility of both towers and the matched draft residual."""

import accord_fit
import compass_fit
import reprise_reward
from reprise_trial import ROOT, validate_split
from v9_collect import digest

ARMS = {"reprise": ("reprise", 1.0)}


def manifest():
    return {
        **accord_fit.manifest(),
        "recurrence": digest(reprise_reward.KNOTS),
        "scorer": digest(reprise_reward.KNOTS.parents[1] / "reprise_reward.py"),
    }


def validated(label="reprise"):
    d = compass_fit.validated(label, root=ROOT, arms=ARMS, config=manifest)
    if d["training"] != accord_fit.validated()["training"]:
        raise ValueError("unmatched PPO or draft data")
    return d


def training():
    validate_split()
    return accord_fit.paired_data(reprise_reward.Reprise)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    sample, keys, menus, pooled, guards, info = training()
    print("data", info, flush=True)
    compass_fit.fit(
        (sample, pooled, guards, info),
        "reprise",
        root=ROOT,
        arms=ARMS,
        config=manifest,
        project="reprise",
    )
    validated()
