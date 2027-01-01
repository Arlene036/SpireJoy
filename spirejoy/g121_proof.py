"""Re-run the complete all-action menus that contain a win. Compare every array."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g121_bank as bank
from g26_eval import HEROES, encode
from g121_bank import BASE, FIELDS, KINDS, rows
from g121_entries import load
from v8_collect import digest

OUT = Path("results/graph121-proof.json")


def verify(part, t, kind):
    full = bank.path(part, t, kind)
    with TemporaryDirectory() as td, patch.object(bank, "BASE", Path(td)):
        (Path(td) / part).mkdir()
        bank.collect((part, t))
        with np.load(full) as x, np.load(bank.path(part, t, kind)) as y:
            if set(x.files) != set(y.files) or any(
                not np.array_equal(x[k], y[k]) for k in x.files
            ):
                raise ValueError("non-reproducible win")


def audit(part):
    tasks = {(t["hero"], t["opening"]): t for t in load(part)}
    ledger = BASE / part / "complete.json"
    data = list(rows(part))
    report = {"ledger": digest(ledger)}
    for h in HEROES:
        for kind in KINDS:
            group = [r for r in data if r["hero"] == h and r["dtype"] == kind]
            if not group:
                continue
            counts = []
            js = []
            lengths = []
            for r in group:
                s = r["results"]
                w = s[:, :, FIELDS.index("won")].astype(bool)
                if w.any():
                    verify(part, tasks[h, r["opening"]], kind)
                    counts.append(int(w.sum()))
                    js.extend(s[:, :, FIELDS.index("J")][w].tolist())
                    lengths.append(int(w.any(0).sum()))
            obs = np.concatenate([r["results"] for r in group], axis=1)
            report[f"{h}/{kind}"] = {
                "menus": len(group),
                "actions": obs.shape[1],
                "branches": int(np.prod(obs.shape[:2])),
                "clear": int(obs[:, :, -2].sum()),
                "won": sum(counts),
                "unique": len(counts),
                "win_counts": sorted(counts),
                "distinct_actions": sum(lengths),
                "J": sorted(js),
                "highlights": sum(j >= 0.7 for j in js),
            }
    return report


if __name__ == "__main__":
    report = {"code": digest(Path(__file__))}
    for part in sys.argv[1:] or ("late", "boss", "fresh"):
        report[part] = audit(part)
        print(part, json.dumps(report[part]), flush=True)
    if len(report) == 4:
        OUT.write_text(encode(report) + "\n")
