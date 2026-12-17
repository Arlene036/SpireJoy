"""Hold the continuation fixed and compare the actual deployment decisions."""

import json
from collections import Counter

import numpy as np

from orbit_probe import policies
from orbit_trial import ROOT
from replica_probe import BLOCKS, checked_predictions
from reprise_audit import COLUMNS, grids
from v9_collect import ROLES, digest, read


def contrast(y, old, new):
    if (
        y.ndim != 3
        or y.shape[0] != 4
        or y.shape[2] != len(COLUMNS)
        or not np.isfinite(y).all()
        or not (0 <= old < y.shape[1] and 0 <= new < y.shape[1])
    ):
        raise ValueError("invalid paired alternatives")
    a, b = y[:, old], y[:, new]
    winners = (a[:, 0] == 1) & (b[:, 0] == 1)
    delta = (b - a)[:, COLUMNS.index("reprise")]
    d = Counter(menus=1, changed=int(old != new))
    if old != new:
        d.update(
            shared_wins=int(winners.sum()),
            better=int((delta[winners] > 1e-9).sum()),
            worse=int((delta[winners] < -1e-9).sum()),
            clean=int(winners.all()),
            all_better=int(winners.all() and (delta > 1e-9).all()),
            all_worse=int(winners.all() and (delta < -1e-9).all()),
        )
    for label in ("win", "reprise", "high", "index"):
        d[label + "_difference"] = float((b - a)[:, COLUMNS.index(label)].sum())
    return d


def audit():
    files = policies()
    answers = {}
    for index in range(len(BLOCKS)):
        tasks, all_scores = checked_predictions(index, files, answer_root=ROOT)
        for role, s, p in tasks:
            _, *branches = read(p)
            for g in branches:
                i, act, _, _, n = g["fork"]
                key = (role, s, act)
                if key in answers:
                    if answers[key][0] != i:
                        raise ValueError("multiple menus per act")
                    continue
                z = {k: xs[f"{p.stem}-{i}"] for k, xs in all_scores.items()}
                if any(len(v) != n or not np.isfinite(v).all() for v in z.values()):
                    raise ValueError("unexpected menu size")
                answers[key] = (i, {k: int(np.argmax(v)) for k, v in z.items()})
    result = {"actors": {k: digest(p) for k, p in files.items()}, "roles": {}}
    for role in ROLES:
        bybase = {k: Counter() for k in ("instinct", "prior", "binary")}
        for s, act, y in grids(role):
            _, which = answers.pop((role, s, act))
            for label, counts in bybase.items():
                counts.update(contrast(y, which[label], which["rules"]))
        result["roles"][role] = bybase
    if answers:
        raise ValueError("unused answers")
    return result


if __name__ == "__main__":
    (ROOT / "transfer.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
