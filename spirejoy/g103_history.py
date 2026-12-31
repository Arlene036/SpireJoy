"""Re-score identical late-stage trajectories and check the one-fight truncation bias."""

import json
from pathlib import Path
from unittest.mock import patch

import g102_ceiling as original
from g26_eval import encode
from g81_reach import read
from joyrm.paired103 import battles, summaries
from joyrm.settled30 import evaluate
from v8_collect import digest


def check(r, old):
    result = {}

    def compare(g, *, full):
        before = evaluate(g, full=full)
        rows = battles(g)
        panels = [summaries(rows[: i + 1]) for i in range(len(rows))]
        if abs(before["joy"] - panels[-1]["old"]) > 1e-9:
            raise ValueError("changed baseline")
        result.update({k: [p[k] for p in panels] for k in ("old", "full", "peak")})
        return before

    with patch.object(original, "evaluate", compare):
        item = original.one(r)
    if item != {k: v for k, v in old.items() if k != "history"}:
        raise ValueError("wrong history")
    return dict(hero=r["hero"], won=item["won"], history=old["history"], **result)


if __name__ == "__main__":
    src = Path("results/graph102-ceiling.json")
    prior = json.loads(src.read_text())["training_paths"]
    subset = [
        r
        for r in read()
        if any(
            t[1] == 3 and t[3] is not None and t[4] == "boss"
            for t in r["best"]["gates"]
        )
    ]
    out = [check(r, o) for r, o in zip(subset, prior, strict=True)]
    Path("results/graph103-history.json").write_text(
        encode(
            {
                "source": digest(Path(__file__)),
                "scorer": digest(Path("joyrm/paired103.py")),
                "reference": digest(src),
                "paths": out,
            }
        )
        + "\n"
    )
    for k in ("old", "full", "peak"):
        print(
            k,
            sum(r[k][-1] >= 0.7 for r in out),
            [round(r[k][-1], 4) for r in out if r["won"]],
        )
