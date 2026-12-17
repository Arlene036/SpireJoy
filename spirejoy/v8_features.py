"""Offline V8-C feature review. Neither policy inference nor PPO loads this table."""

import csv
from pathlib import Path

import numpy as np

FIELDS = ("families", "trigger", "support", "produces", "scope")
TABLE = Path(__file__).with_name("v8_archetypes.tsv")


def terms(raw):
    return {x for x in raw.split(",") if x and x not in {"-", "unknown"}}


class Archetypes:
    """One row per entity and upgrade variant. Normalize each field independently."""

    def __init__(self, path=TABLE):
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.entries = {}
        self.columns = {
            k: sorted(set().union(*(terms(r[k]) for r in rows))) for k in FIELDS
        }
        self.width = sum(len(x) + 1 for x in self.columns.values())
        for row in rows:
            key = tuple(row[k] for k in ("type", "entity", "variant"))
            if key in self.entries or key[2] not in ("shared", "base", "up"):
                raise ValueError(key)
            self.entries[key] = row

    def encode(self, kind, entity, upgraded, *, build, review=False):
        row = self.entries.get(
            (kind, entity, "up" if upgraded else "base"),
            self.entries.get((kind, entity, "shared")),
        )
        if not row or (
            not review and (row["build"] != build or row["status"] != "verified")
        ):
            return np.zeros(self.width, dtype=np.float32)
        features = []
        for k, columns in self.columns.items():
            items = terms(row[k])
            v = np.array([word in items for word in columns], dtype=np.float32)
            if items:
                v /= np.linalg.norm(v)
            # Known empty support ("-") differs from an unobserved field.
            features.extend(v)
            features.append(float(row[k] not in ("", "unknown")))
        return np.asarray(features, dtype=np.float32)
