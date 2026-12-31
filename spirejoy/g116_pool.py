"""Post-hoc replication over disjoint openings with identical actor and sampler hashes."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g116_eval import stamp
from v8_collect import digest

RESULT = Path("results/graph116-pool.json")
LABELS = ("act1", "act2", "won", "complete_j", "joy_win")
MAPPING = {
    112: {"control": "local", "local": "full"},
    113: {"control": "local"},
    114: {"control": "local"},
    115: {"control": "local"},
}


def signature(a):
    return (
        a["source"],
        sorted(a["files"].values()),
        {k: v for k, v in a["actor"].items() if k != "arm"},
        {k: v for k, v in a["sampler"].items() if k != "SPIRE_RELATION"},
    )


def report():
    files = {}

    @lru_cache(None)
    def fetch(i, key):
        name = MAPPING.get(i, {}).get(key, key)
        path = Path(f"runs/g{i}/{name}.jsonl")
        files[str(path)] = digest(path)
        if i != 116:
            record = Path(f"results/graph{i}.json")
            files[str(record)] = digest(record)
            if json.loads(record.read_text())["files"][name] != files[str(path)]:
                raise ValueError("changed historical sample")
        out = {}
        with path.open() as f:
            if signature(json.loads(next(f))) != signature(stamp(key)):
                raise ValueError(("actor mismatch", i, key))
            for line in f:
                row = json.loads(line)
                idx = (row["hero"], row["opening"])
                if idx in out or idx[0] not in HEROES:
                    raise ValueError("invalid start")
                out[idx] = [float(row[z]) for z in LABELS[:4]] + [
                    float(row["won"] and row["complete_j"] >= 0.70)
                ]
        if len(out) != 2000:
            raise ValueError("missing start")
        return out

    groups = {}
    for a, b, panels in [
        ("practice", "binary", [112, 113, 114, 115, 116]),
        ("practice", "bridge", [115, 116]),
        ("control", "parent", [112, 113, 114, 115, 116]),
        ("local", "control", [112, 116]),
    ]:
        starts = set()
        pairs = []
        for i in panels:
            x, y = fetch(i, a), fetch(i, b)
            if x.keys() != y.keys() or starts.intersection(x):
                raise ValueError("overlapping or missing starts")
            starts.update(x)
            pairs.extend((h, x[h, s], y[h, s]) for h, s in x)
        rec = {"panels": panels}
        for hero in HEROES:
            arr = np.array([[l, r] for h, l, r in pairs if h == hero])
            if arr.shape != (len(panels) * 1000, 2, len(LABELS)):
                raise ValueError("mismatched games")
            rec[hero] = {
                "n": len(arr),
                "means": {k: arr[:, i].mean(0).tolist() for i, k in enumerate([a, b])},
                "differences": {
                    k: paired(arr[:, 0, j] - arr[:, 1, j]) for j, k in enumerate(LABELS)
                },
            }
        groups[a + "-" + b] = rec
        print(a, b, [(h, rec[h]["differences"]["act1"]) for h in HEROES], flush=True)
    return {
        "source": digest(Path(__file__)),
        "files": files,
        "arms": groups,
        "fields": LABELS,
    }


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
