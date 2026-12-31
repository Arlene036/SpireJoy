"""Act 2 interventions, with the opening (not the rollout) as the sampling unit."""

from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g112_bank import file
from g112_entries import PILOT, REPS, collect, path
from g112_play import HOLD, PAIRS, held
from v8_collect import digest

FIELDS = (
    "first",
    "three",
    "reached",
    "passed",
    "won",
    "clears",
    "first_j",
    "act_j",
    "earned",
    "cap",
)
RESULT = Path("results/graph112-entries.json")


def aggregate(rows):
    out = {key: sum(r[key] for r in rows) for key in FIELDS}
    return dict(out, n=len(rows), loss=Counter(r["loss"] for r in rows))


def vector(rows, reps):
    ids = [(r["opening"], r["rep"]) for r in rows]
    if ids != [(s, i) for s in sorted({s for s, _ in ids}) for i in range(reps)]:
        raise ValueError("unordered or incomplete cluster")
    a = np.array([[r[key] for key in FIELDS] for r in rows], float)
    return a.reshape(-1, reps, len(FIELDS)).mean(1)


def panel(data, reps, pairs):
    ids = [[(r["opening"], r["rep"]) for r in rows] for rows in data.values()]
    if not all(x == ids[0] for x in ids):
        raise ValueError("mismatched panels")
    a = {k: vector(rows, reps) for k, rows in data.items()}
    deltas = {x + "-" + y: a[x] - a[y] for x, y in pairs if x in a and y in a}
    if "build" in data:
        for x, y in (("build", "control"), ("combat", "full")):
            if any(
                (r["first"], r["first_j"]) != (s["first"], s["first_j"])
                for r, s in zip(data[x], data[y], strict=True)
            ):
                raise ValueError("build changed first combat")
        deltas["interaction"] = (a["full"] - a["combat"]) - (a["build"] - a["control"])
    return {
        "openings": len(ids[0]) // reps,
        "runs": {k: aggregate(rows) for k, rows in data.items()},
        "differences": {
            k: {key: paired(col) for key, col in zip(FIELDS, v.T, strict=True)}
            for k, v in deltas.items()
        },
    }


def report():
    out = {"source": digest(Path(__file__)), "files": {}}
    for split, keys in (("train", PILOT), ("hold", HOLD)):
        pairs = (
            PAIRS
            if split == "hold"
            else (
                ("wide", "saving"),
                ("saving", "blend"),
                ("blend", "net"),
                ("saving", "cold"),
            )
        )
        data = {k: held(k) if split == "hold" else collect(split, k) for k in keys}
        out["files"].update(
            {str(p): digest(p) for p in [file(split), *(path(split, k) for k in keys)]}
        )
        out[split] = {
            h: panel(
                {k: [r for r in arr if r["hero"] == h] for k, arr in data.items()},
                REPS[split],
                pairs,
            )
            for h in HEROES
        }
    return out


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
