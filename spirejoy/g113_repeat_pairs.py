"""Post-hoc sensitivity of two-stream labels. Never supply these streams to fitting."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g113_bank as bank
from g26_eval import HEROES, encode
from v8_collect import digest

ROOT = bank.BASE / "replicate"
RESULT = Path("results/graph113-reliability.json")
STREAM = 113062793
original_key = bank.key
original_exec = bank.execute


def rerun(c, e):
    if "SPIRE_FORK53" in e:
        e = dict(e, SPIRE_STREAM=str(STREAM))
    return original_exec(c, e)


def key(split):
    if split != "hold":
        raise ValueError("only diagnostic hands")
    return dict(original_key(split), extra=STREAM, script=digest(Path(__file__)))


def tally(y, new, teacher):
    i, j = bank.pairs(y)
    d = new[:, :, 0] * (0.7 + 0.3 * new[:, :, 1])
    positive = ((d[:, i] - d[:, j]) > 0.02).all(0)
    negative = ((d[:, j] - d[:, i]) > 0.02).all(0)
    joy = (y[:, j, 0] == 1).all(0)
    out = {}
    for name, mask in (
        ("all", np.ones(len(i), bool)),
        ("joy", joy),
        ("opposed", teacher[i] < teacher[j]),
    ):
        out[name] = Counter(
            n=int(mask.sum()),
            confirmed=int(positive[mask].sum()),
            flipped=int(negative[mask].sum()),
            unresolved=int((~(positive | negative))[mask].sum()),
        )
    return out


def report(workers=None):
    first = list(bank.data("hold"))
    out = {
        "initial": digest(bank.path("hold")),
        "source": digest(Path(__file__)),
        "stream": STREAM,
    }
    with patch.multiple(bank, BASE=ROOT, execute=rerun, key=key):
        second = list(bank.data("hold", workers))
        out["replication"] = digest(bank.path("hold"))
    for h in HEROES:
        out[h] = {}
        changed = 0
        for (a, s, m, y), (b, t, n, v) in zip(first, second, strict=True):
            if (
                (a, s) != (b, t)
                or m.keys() != n.keys()
                or any(not np.array_equal(m[k], n[k]) for k in m)
            ):
                raise ValueError("changed menus")
            if h != a:
                continue
            changed += int(not np.array_equal(y, v))
            for k, x in tally(y, v, m["logits"]).items():
                out[h].setdefault(k, Counter()).update(x)
        if not changed:
            raise ValueError("no stream variation")
        out[h]["changed_menus"] = changed
    return out


if __name__ == "__main__":
    result = report(int(sys.argv[1]))
    RESULT.write_text(encode(result) + "\n")
    print(result)
