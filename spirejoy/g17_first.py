"""Give the first eligible decision its own share of the combat loss, independent of its action or outcome."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g17_collect import DATA, ROLES, TRAIN, digest, read, write
from g17_contact import CACHE, spec, validate
from g17_data import LABELS, split_rows
from kg_fit import batches
from v9_data import decode


def first_batches(net, delta):
    if spec() != json.loads((CACHE / "plan.json").read_text()):
        raise ValueError("different replay code")
    log = json.loads((CACHE / "records.json").read_text())
    stats = {h: Counter() for h in ROLES}
    for_fit = []
    outcomes = defaultdict(list)
    for s in TRAIN:
        for role in ROLES:
            src = DATA / f"{role}-{s}.gz"
            extra = CACHE / f"{src.stem}.bin"
            label = json.loads((LABELS / f"{src.stem}.json").read_text())
            g, *lines = read(src)
            seen = {
                b["start"]: rows
                for b, rows in split_rows(lines, decode(src.with_suffix(".bin")))
            }
            first = list(validate(g, lines, extra, role, s))
            if log[src.stem] != [digest(src), digest(extra), len(first)] or label[
                "inputs"
            ][0] != digest(src):
                raise ValueError("first exposure changed")
            for b, row in first:
                i, _, rep, a, _ = b["fork"]
                v = delta(np.asarray(label["roots"][str(i)]), rep, a)[2]
                sample = seen[b["start"]]
                same = [r for r in sample if r["index"] == row["index"]]
                if same and (
                    same[0]["a"] != row["a"]
                    or not np.array_equal(same[0]["logits"], row["logits"])
                ):
                    raise ValueError("replayed decision changed")
                stats[role].update(
                    rows=1,
                    with_signal=int(v != 0),
                    already_sampled=int(bool(same)),
                    new_with_signal=int(v != 0 and not same),
                )
                outcomes[role].append(v)
                for_fit.append(
                    {
                        "key": role,
                        "route": 2,
                        "raw": row,
                        "adv": v,
                        "bias": np.zeros_like(row["logits"]),
                    }
                )
    for h, values in outcomes.items():
        rms = np.sqrt(np.mean(np.square(values)))
        if not rms > 0:
            raise ValueError("uninformative first exposures")
        for row in for_fit:
            if row["key"] == h:
                row["adv"] /= rms
                row["weight"] = 0.5 / len(values)
    if set(outcomes) != set(ROLES):
        raise ValueError("empty role")
    write(
        Path("results/graph17-first.json"),
        {"audit": stats, "source": spec(), "records": digest(CACHE / "records.json")},
    )
    return batches(net, for_fit)
