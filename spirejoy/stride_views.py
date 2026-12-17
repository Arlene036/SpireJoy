"""Offline inspection and simulator replay. No feedback or human inputs."""

import argparse
import sys

import delta_views
import horizon_choices
from duet_play import main
from stride_collect import DEV, ROOT, actors
from stride_fit import LABELS
from stride_trial import POLICIES, verify, weights

NAMES = {**delta_views.LABELS, "rules": "Stride", "joint": "终局规则"}


def run(folder, role, opening, *, full=False):
    return delta_views.run(folder, role, opening, full=full, allowed=LABELS)


def files():
    return {
        k: actors()[-1]
        if k == "parent"
        else weights("stride" if k == "rules" else k)[-1]
        for k in NAMES
    }


def views(view):
    if view == "choices":
        horizon_choices.generate(root=ROOT, policies=files, labels=NAMES)
    else:
        delta_views.review(
            root=ROOT,
            seeds=DEV,
            policies=POLICIES,
            checker=verify,
            names=NAMES,
            main_key="stride",
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["play"]:
        sys.argv.pop(1)
        main(run, ROOT / "stride")
    else:
        p = argparse.ArgumentParser()
        p.add_argument("view", choices=["choices", "review"])
        views(p.parse_args().view)
