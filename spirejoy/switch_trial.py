"""Full autonomous runs on unseen opening indices. Never replay a forced action."""

import argparse

from replica_probe import BLOCKS
from soft_fit import STARTS, actor_files
from soft_fit import validated as checked_start
from soft_trial import PROBE
from switch_collect import ALT, ROOT, TRAIN
from switch_fit import ARMS, validated
from v8_collect import BASE
from v9_collect import CAL, PANEL, ROLES, TEST, collect
from v9_collect import read as read_run

PANEL_NEW = range(96840000, 96840048)
POLICIES = ("instinct", "start", *ARMS)


def exports(label):
    if label == "instinct":
        return [BASE, BASE]
    if label == "start":
        checked_start("soft_win")
        return actor_files(ALT)
    validated(label)
    return actor_files(ROOT / label)


def validate_split():
    if set(PANEL_NEW) & set().union(*BLOCKS, TRAIN, STARTS, CAL, PANEL, PROBE, TEST):
        raise ValueError("shared opening")


def run(label, jobs):
    validate_split()
    where = ROOT / ("eval-" + label)
    paths = exports(label)
    collect(
        where,
        paths[:2],
        PANEL_NEW,
        "eval",
        jobs,
        draft=paths[2] if len(paths) == 3 else None,
    )
    for role in ROLES:
        for i in PANEL_NEW:
            (g,) = read_run(where / f"{role}-{i}.gz")
            if "fork" in g:
                raise ValueError("intervention at deployment")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=4)
    opt = cli.parse_args()
    run(opt.label, opt.jobs)
