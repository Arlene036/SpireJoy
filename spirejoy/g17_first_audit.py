"""After collection, compare sparse reservoirs to the first legal window, by type only."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g17_audit import offered
from g17_collect import DATA, OUT, ROLES, TRAIN, digest, read, write
from g17_contact import CACHE, spec, validate
from g17_data import LABELS, split_rows
from kg_report import load_vocab
from v9_data import decode


def inspect(role, records, labels):
    totals = Counter()
    types = defaultdict(Counter)
    vocab = load_vocab()
    for s in TRAIN:
        tag = f"{role}-{s}"
        src = DATA / (tag + ".gz")
        extra = CACHE / (tag + ".bin")
        path = LABELS / (tag + ".json")
        if records[tag][:2] != [digest(src), digest(extra)] or labels[tag] != digest(
            path
        ):
            raise ValueError("changed replay")
        y = json.loads(path.read_text())
        g, *lines = read(src)
        opts = {p[-1]: p[2] for p in g["picks"]}
        first = {b["start"]: row for b, row in validate(g, lines, extra, role, s)}
        if len(first) != records[tag][2]:
            raise ValueError("invalid first opportunities")
        for b, rows in split_rows(lines, decode(src.with_suffix(".bin"))):
            i, _, r, a, _ = b["fork"]
            kind, v = opts[i][a]
            if kind != 17:
                continue
            row = first.pop(b["start"], None)
            retained = [x for x in rows if offered(x, v)]
            if retained and (row is None or row["index"] > retained[0]["index"]):
                raise ValueError("earlier sampled opportunity")
            pay = np.asarray(y["roots"][str(i)])[:, a, 2]
            active = pay[0] != pay[1]
            hit = row is not None
            taken = hit and row["a"] in offered(row, v)
            stats = Counter(
                trials=1,
                with_first=int(hit),
                with_signal=int(hit and active),
                additional=int(hit and active and not retained),
                plays=int(taken),
                plays_with_signal=int(taken and active),
                plays_higher=int(taken and pay[r - 1] > pay[2 - r]),
            )
            totals.update(stats)
            types[vocab[v][1].removesuffix("_CARD")].update(stats)
        if first:
            raise ValueError("unknown first opportunity")
    return {"total": totals, "cards": types}


if __name__ == "__main__":
    if json.loads((CACHE / "plan.json").read_text()) != spec():
        raise ValueError("changed collection")
    report = {
        role: inspect(
            role,
            json.loads((CACHE / "records.json").read_text()),
            json.loads((OUT / "receipts.json").read_text()),
        )
        for role in ROLES
    }
    write(Path("results/graph17-first-audit.json"), report)
    print([r["total"] for r in report.values()])
