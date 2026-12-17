"""Extra forced continuations for ranking. Preserve the PPO and KL samples."""

from hashlib import sha256

import numpy as np

from accord_fit import score
from duet_data import complete, training
from duet_reward import Duet
from pivot_extend import EXTRA, schedule, verify
from v9_collect import digest, read
from v9_data import load_parent


def original():
    sample, keys, base, pooled, guards, info = training()
    del sample
    old, cross = complete(keys, pooled)
    return keys, base, old, guards, info, cross


def extend(keys):
    roots, coverage, mains = schedule()
    counts = verify(roots, mains)
    used = {(p.stem, i) for p, i in keys}
    if len(used) != len(keys) or used.intersection(roots.items()):
        raise ValueError("overlapping interventions")
    # These are training inputs, never a validation set. Count overlaps with
    # the unchanged KL reference drawn from the original natural prefixes.
    guard = set()
    for (role, seed), game in mains.items():
        key = f"{role}-{seed}"
        eligible = [
            i
            for _, _, opts, _, i in game["picks"]
            if len(opts) > 1 and (key, i) not in used
        ]
        for j in np.linspace(0, len(eligible) - 1, min(8, len(eligible)), dtype=int):
            guard.add((key, eligible[j]))
    if len(guard) != 999:
        raise ValueError("guard sample drift")
    stamp = sha256()
    fresh = []
    extra = []
    for key, i in sorted(roots.items()):
        p = EXTRA / (key + ".gz")
        role, s = key.split("-")
        rule = Duet(role)
        main, *branches = read(p)
        _, rows, _, grids = load_parent(
            (role, int(s), p), None, taste=rule.base, sweep=True
        )
        (opts,) = [opts for _, _, opts, _, j in main["picks"] if i == j]
        y = score(branches, i, 1, rule, (1, len(opts), 3))
        if not np.array_equal(y[:, :, :2], grids[i]):
            raise ValueError("inconsistent terminal reward")
        fresh.append((p, i))
        extra.append((role, 1, "opening", rows[i], y, opts))
        stamp.update(bytes.fromhex(digest(p)))
    return (
        fresh,
        extra,
        {
            "roles": counts,
            "coverage": coverage,
            "files": stamp.hexdigest(),
            "guard_overlap": len(guard.intersection(roots.items())),
        },
    )
