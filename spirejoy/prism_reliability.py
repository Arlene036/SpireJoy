"""Agreement of terminal branch orderings under two common policy streams.

An observed pair is not an independent opening. Aggregate descriptive counts
only. Never read a development result or use card identities to select a pair.
"""

import argparse
import json
from collections import Counter
from itertools import combinations

import numpy as np

from delta_data import returns
from duet_reward import Duet
from prism_collect import ROOT, TRAIN, actors
from prism_forks import BINARY, MAX_PROB, REPS, schedule
from v9_collect import ROLES, digest, read


def compare(scores):
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 2
        or values.shape[0] != 2
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("expected two full bounded score vectors")
    hist = Counter(menus=1)
    agrees = False
    disagrees = False
    for a, b in combinations(range(values.shape[1]), 2):
        x, y = values[:, a] - values[:, b]
        hist["pairs"] += 1
        if min(abs(x), abs(y)) <= 1.0e-8:
            hist["tie_in_either"] += 1
        elif x * y > 0:
            hist["same_order"] += 1
            agrees = True
        else:
            hist["reversed"] += 1
            disagrees = True
    hist["menus_any_reversal"] += int(disagrees)
    hist["menus_any_agreement"] += int(agrees)
    return hist


def summary(partial=False):
    sources = list(map(digest, (BINARY, *actors())))
    seen = set()
    rules = {k: Duet(k) for k in ROLES}
    result = {
        k: {"win": Counter(), "rules": Counter(), "within_winners": Counter()}
        for k in ROLES
    }
    for p in sorted((ROOT / "continuations").glob("*/summary.json")):
        d = json.loads(p.read_text())
        folder = p.parent
        mode, *fingerprints, starts = json.loads((folder / "config.json").read_text())
        batch = {TRAIN.index(s) for s in starts}
        roots = json.loads((folder / "roots.json").read_text())
        if (
            d["program"] != sources[0]
            or d["support"] != MAX_PROB
            or mode != "sweep"
            or d["repetitions"] != REPS
            or REPS != 2
            or seen & batch
            or fingerprints != sources
            or roots != schedule(sorted(batch))
        ):
            raise ValueError("mixed or duplicate fork data")
        seen |= batch
        for key, i in roots.items():
            role = key.split("-")[0]
            g, *children = read(folder / (key + ".gz"))
            ((act, _, opts, _, _),) = [x for x in g["picks"] if x[-1] == i]
            n = len(opts)
            if [x["fork"] for x in children] != [
                [i, act, j, a, n] for j in range(2) for a in range(n)
            ]:
                raise ValueError("missing or reordered outcomes")
            rule = rules[role]
            y = np.array(
                [[c["won"], rule.base.target(c), rule.target(c)] for c in children]
            ).reshape(2, n, 3)
            result[role]["win"].update(compare(y[:, :, 0]))
            r = returns(y, False)
            result[role]["rules"].update(compare(r))
            ok = y[:, :, 0].all(axis=0)
            if ok.sum() >= 2:
                result[role]["within_winners"].update(compare(r[:, ok]))
    done = len(seen) == len(TRAIN)
    if not seen or (not done and not partial):
        raise ValueError("terminal branches not complete")
    return {"complete": done, "opening_indices": len(seen), "roles": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    print(json.dumps(summary(p.parse_args().partial), indent=2))
