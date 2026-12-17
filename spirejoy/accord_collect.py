"""Cross natural training menus with another continuation. Never inspect card identity."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from hashlib import sha256

from accord_trial import ROOT
from tempo_trial import NATURAL, actors
from tempo_trial import ROOT as TEMPO
from v9_collect import ACTOR, PARENT, ROLES, collect, digest, read, weights

OUT = ROOT / "recheck"


def plan():
    roots = {}
    for role in ROLES:
        strata = {a: [] for a in (1, 2, 3)}
        for s in NATURAL:
            name = f"{role}-{s}"
            _, first, *_ = read(TEMPO / "new" / (name + ".gz"))
            i, act, *_ = first["fork"]
            strata[act].append((sha256(name.encode()).digest(), name, i))
        for candidates in strata.values():
            if len(candidates) < 4:
                raise ValueError("insufficient natural screens")
            for _, name, i in sorted(candidates)[:4]:
                roots[name] = i
    return roots


def alternate():
    build, combat = weights(PARENT)
    return [build, combat, build]


def audit():
    roots = plan()
    files = [ACTOR, *actors("collect"), *alternate()]
    if (
        json.loads((OUT / "config.json").read_text())
        != ["sweep", *map(digest, files), list(NATURAL)]
        or json.loads((OUT / "roots.json").read_text()) != roots
        or {p.stem for p in OUT.glob("*.gz")} != set(roots)
    ):
        raise ValueError("mismatched training recheck")
    for name, i in roots.items():
        p = OUT / (name + ".gz")
        old, *base = read(TEMPO / "new" / p.name)
        new, *other = read(p)
        if (
            old != new
            or base[0]["fork"][0] != i
            or [g["fork"] for g in base] != [g["fork"] for g in other]
        ):
            raise ValueError("changed state or intervention")
    return roots


def legacy_check(jobs=2):
    """First training start of each role, first menu, first stream, all options."""
    from vector_pilot import inputs

    items = inputs()[:2]
    roots = {p.stem: read(p)[1]["fork"][0] for _, _, p in items}

    with redirect_stdout(sys.stderr):
        collect(
            ROOT / "legacy", weights(PARENT), [items[0][1]], "sweep", jobs, roots=roots
        )
    for _, _, p in items:
        runs = read(ROOT / "legacy" / p.name)
        if len(runs) < 3 or runs != read(p)[: len(runs)]:
            raise ValueError("archive replay changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    prefix = actors("collect")
    collect(
        OUT,
        prefix[:2],
        NATURAL,
        "sweep",
        parser.parse_args().jobs,
        roots=plan(),
        sparse=True,
        draft=prefix[2],
        after=alternate(),
    )
    print("Verified", len(audit()))
