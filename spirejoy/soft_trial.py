"""Predefined development evaluation for the reward-screen projection trial."""

import argparse

from curve_fresh import FRESH
from pulse_fit import EVAL, STARTS, SWEEP
from replica_probe import BLOCKS
from soft_fit import ROOT, check
from v8_collect import BASE
from v9_collect import (
    ACTOR,
    CAL,
    PANEL,
    PARENT,
    ROLES,
    TEST,
    collect,
    digest,
    train_starts,
    weights,
)
from video_rules_audit import check_manifest

PROBE = range(96830000, 96830048)
REPLAY = STARTS[:2]
ARMS = ("cold_win", "cold_pulse", "soft_win", "soft_pulse")


def parity(jobs):
    """Test old sweeps against the extra Rust route, including saved logits."""
    where = ROOT / "same"
    actors = weights(PARENT)
    if check_manifest(SWEEP, "sweep", STARTS)[1:] != [digest(p) for p in actors]:
        raise ValueError("invalid comparison policy")
    collect(where, actors, REPLAY, "sweep", jobs, draft=actors[0])
    return verify_parity()


def verify_parity():
    where = ROOT / "same"
    check(where, [*weights(PARENT), weights(PARENT)[0]], REPLAY, "sweep")
    for k in ROLES:
        for s in REPLAY:
            for ext in (".gz", ".bin", ".bin.h"):
                f = f"{k}-{s}{ext}"
                if digest(where / f) != digest(SWEEP / f):
                    raise ValueError("old rollout failed byte equality: " + f)
    return len(REPLAY) * len(ROLES)


def check_panel():
    other = set().union(
        CAL, PANEL, TEST, FRESH, EVAL, STARTS, train_starts(0, 0), *BLOCKS
    )
    if set(PROBE) & other:
        raise ValueError("reused opening")


def run(label, jobs):
    check_panel()
    out = ROOT / ("eval-" + label)
    if label == "instinct":
        collect(out, [BASE, BASE], PROBE, "eval", jobs)
        return
    from soft_fit import validated

    validated(label)
    folder = ROOT / label
    collect(
        out,
        weights(folder),
        PROBE,
        "eval",
        jobs,
        draft=folder / "draft.e2ew",
        actor=ACTOR,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", choices=["parity", "instinct", *ARMS])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.label == "parity":
        print("byte-matched", parity(a.jobs), flush=True)
    else:
        run(a.label, a.jobs)
