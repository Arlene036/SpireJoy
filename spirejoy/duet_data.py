"""Duet training data. Interventions use anonymous coverage and identical prefixes."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import numpy as np

from accord_fit import paired_data, score
from duet_reward import Duet
from duet_trial import ROOT, validate_split
from orbit_balance import DEST, STARTS, schedule
from orbit_cross import CROSS, views
from orbit_fit import expanded
from orbit_trial import actors
from tempo_data import collect_sample
from tempo_trial import actors as warm
from v9_collect import ACTOR, ROLES, collect, digest, read

EXTRA = ("rules_build", "orbit")


def lineup(arm):
    return views(CROSS[arm], {k: actors(k) for k in set(CROSS[arm])})


def verify(folder, files, roots):
    if (
        json.loads((folder / "config.json").read_text())
        != ["sweep", digest(ACTOR), *map(digest, files), list(STARTS)]
        or json.loads((folder / "roots.json").read_text()) != roots
        or {p.stem for p in folder.glob("*.gz")} != set(roots)
    ):
        raise ValueError("incomplete or changed paired schedules")


def dataset(*, scorer, observe_menu):
    validate_split()
    entries, exclude = expanded()
    roots, counts = schedule()
    verify(DEST, warm("collect"), roots)
    mains = {(k, s): p for kind, k, s, p in entries if kind == "new"}
    from tempo_trial import NATURAL
    from tempo_trial import ROOT as OLD

    for s in NATURAL:
        for k in ROLES:
            mains[k, s] = OLD / "new" / f"{k}-{s}.gz"
    for key, i in sorted(roots.items()):
        k, s = key.split("-")
        s = int(s)
        p = DEST / (key + ".gz")
        parent, *runs = read(p)
        if (
            parent != read(mains[k, s])[0]
            or (k, s, i) in exclude
            or not runs
            or any(g["fork"][0] != i for g in runs)
        ):
            raise ValueError("unmatched main or duplicate intervention")
        entries.append(("extension", k, s, p))
        exclude.add((k, s, i))
    sample, menus, guards, info = collect_sample(
        additional=entries, exclude=exclude, scorer=scorer, observe_menu=observe_menu
    )
    if (
        len(menus) != 307
        or info["options"] != 1234
        or info["draws"] != 7680
        or len(exclude) != 88
    ):
        raise ValueError("incomplete balanced coverage")
    info["coverage"] = counts
    return sample, menus, guards, info


def training():
    return paired_data(Duet, build=dataset)


def complete(keys, pooled):
    roots = json.loads((DEST / "roots.json").read_text())
    for arm in EXTRA:
        verify(ROOT / arm, [*warm("collect"), *lineup(arm)], roots)
    result = []
    audit = {k: Counter() for k in ROLES}
    stamp = sha256()
    for (path, index), menu in zip(keys, pooled, strict=True):
        k, act, group, r, grid, options = menu
        if path.parent == DEST:
            base, *forks = read(path)
            if roots[path.stem] != index or len(grid) != 1:
                raise ValueError("wrong menu")
            branches = [grid]
            for arm in EXTRA:
                suffix = ROOT / arm / path.name
                stamp.update(bytes.fromhex(digest(suffix)))
                main, *rows = read(suffix)
                if base != main or [g["fork"] for g in forks] != [
                    g["fork"] for g in rows
                ]:
                    raise ValueError("different actions")
                branches.append(score(rows, index, act, Duet(k), grid.shape))
            grid = np.concatenate(branches)
            log = audit[k]
            log.update(menus=1, options=len(options))
            for label, rows in zip(("warm", *EXTRA), grid, strict=True):
                log.update(
                    {
                        label + "_wins": int(rows[:, 0].sum()),
                        label + "_utility": float(
                            rows @ [0.2, 0, 0.8] @ np.ones(len(options))
                        ),
                    }
                )
            x, y = grid[1:]
            log["win_flips"] += int(np.sum(x[:, 0] != y[:, 0]))
            log["both_win"] += int(np.sum((x[:, 0] * y[:, 0]) > 0))
            for a in range(len(x)):
                for b in range(a):
                    if min(x[a, 0], x[b, 0], y[a, 0], y[b, 0]) == 1:
                        v = (x[a, 2] - x[b, 2]) * (y[a, 2] - y[b, 2])
                        log["quality_pairs"] += 1
                        log["reversals"] += int(v < 0)
        result.append((k, act, group, r, grid, options))
    if sum(len(m[4]) * len(m[5]) for m in result) != 2863:
        raise ValueError("unpaired rollout totals")
    return result, {"roles": audit, "files": stamp.hexdigest()}


def collect_cross(jobs):
    roots, _ = schedule()
    pre = warm("collect")
    verify(DEST, pre, roots)
    for arm in EXTRA:
        collect(
            ROOT / arm,
            pre[:2],
            STARTS,
            "sweep",
            jobs,
            roots=roots,
            sparse=True,
            draft=pre[2],
            after=lineup(arm),
        )
        verify(ROOT / arm, [*pre, *lineup(arm)], roots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    collect_cross(parser.parse_args().jobs)
