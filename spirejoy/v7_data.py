"""All-action simulator forks with paired continuation policies and fixed floor strata."""

import argparse
import random
import sys

import numpy as np
import torch

from v2_env import ROLES, batch, load, run, store
from v2_train import digest
from v4_data import D
from v4_explore import validate
from v4_train import AGENT, actor, fingerprint, guard
from v6_scale import balanced

OUT = D / "train" / "v7"
STARTS = tuple(random.Random(7030).sample(range(31000000, 32000000), 96))
FLOORS = (2, 5, 9, 13, 18, 24, 31, 38)
SCHEMA = "paired-branches-1"


def eligible(p, floor):
    return (
        p["floor"] >= floor
        and p["type"] == 10
        and set(p["kinds"]) == {17, 18}
        and p["kinds"].count(18) == 1
    )


def location(stamp, c, s, mode):
    return OUT / SCHEMA / stamp / f"{c}-{s}-{mode}.gz"


def explore(model, c, i, mode):
    """Same prefix. After the split, match random perturbations by decision index."""
    greedy = actor(model)
    s = STARTS[i]
    floor = FLOORS[i % len(FLOORS)]

    def decide(role, p, h, past):
        a = greedy(role, p, h, past)
        if mode == 1 and past and any(x.get("saved") for x in past):
            rng = np.random.default_rng([s, ROLES.index(c), len(past)])
            temp = 0.23 if 17 in p["kinds"] else 0.42
            return int(
                np.argmax(np.asarray(p["new"]) + temp * rng.gumbel(size=len(p["new"])))
            )
        return a

    return run(
        c,
        s,
        decide,
        soft=i % 3 == 0,
        fork=lambda p, _: eligible(p, floor),
        observe=True,
    )


def unpack(d, c, i, mode, stamp, sim):
    if (
        d["role"],
        d["seed"],
        d["agent"],
        d["producer"],
        d["soft"],
        d["mode"],
        d["schema"],
    ) != (c, STARTS[i], sim, stamp, i % 3 == 0, mode, SCHEMA):
        raise ValueError("Unexpected source")
    j = next(
        (k for k, p in enumerate(d["path"]) if eligible(p, FLOORS[i % len(FLOORS)])),
        None,
    )
    if j is None:
        if d.get("siblings"):
            raise ValueError("Unexpected fork")
        return None, []
    group = validate(d, stamp, j)
    for e in group:
        if (
            (e["role"], e["seed"], e["soft"]) != (c, STARTS[i], i % 3 == 0)
            or e["outcome"] not in ("won", "lost")
            or len(e["events"]) != len(e["trace"])
            or e["trace"][: d["path"][j]["seen"]] != d["trace"][: d["path"][j]["seen"]]
        ):
            raise ValueError("Invalid continuation")
    return j, sorted(group, key=lambda e: e["path"][j]["selected"])


def collect(jobs):
    torch.set_num_threads(1)
    sys.addaudithook(guard)
    model = balanced()
    stamp, sim = fingerprint(model), digest(AGENT)

    def one(c, i):
        s = STARTS[i]
        pn = 0
        wins = 0
        for mode in (0, 1):
            path = location(stamp, c, s, mode)
            if not path.exists():
                d = explore(model, c, i, mode)
                store(
                    path, dict(d, producer=stamp, agent=sim, mode=mode, schema=SCHEMA)
                )
            j, group = unpack(load(path), c, i, mode, stamp, sim)
            if j is None:
                if mode:
                    raise ValueError("Missing second fork")
                break
            pn += len(group)
            wins += sum(e["outcome"] == "won" for e in group)
        return c, i, pn, wins

    batch(one, [(c, i) for i in range(len(STARTS)) for c in ROLES], jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    collect(parser.parse_args().jobs)
