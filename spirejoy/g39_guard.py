"""Reprice the four historical timeout cases and an unselected earlier panel."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g30_rollout import collect
from g38_eval import POLICIES, read
from joyrm.finish39 import adjust, horizon, truncate
from joyrm.settled30 import credit, evaluate, scalar, window


def examine(item):
    key, h, row = item
    _, g = collect(POLICIES[key], h, row["opening"], STREAM)
    old = evaluate(g, full=True)
    new = adjust(g, old)
    if abs(old["joy"] - row["complete_j"]) > 1e-7 or row["picks"] != g["picks"]:
        raise ValueError("prior replay mismatch")
    ordered = sorted(g["bosses"].items(), key=lambda x: int(x[0]))
    checked = [scalar(truncate(b)) for _, b in ordered]
    if abs(new["joy"] - sum(checked) / max(1, len(checked))) > 1e-7:
        raise ValueError("shortcut mismatch")
    stats = Counter(
        n=1,
        before=old["joy"],
        after=new["joy"],
        truncated=int(new["joy"] < old["joy"] - 1e-9),
        increased=int(new["joy"] > old["joy"] + 1e-9),
    )
    if row["cap"]:
        b = ordered[-1][1]
        return {
            "last": horizon(b),
            "turn": window(b, True),
            "early": scalar(credit(b)[0]),
            "old": scalar(credit(b, limit=window(b, True))[0]),
            "new": checked[-1],
        }
    return stats


def main(workers):
    summary = {}
    with ThreadPoolExecutor(workers) as pool:
        examples = [
            ("warm", h, r)
            for rep in (False, True)
            for h, rs in read("warm", rep).items()
            for r in rs
            if r["cap"]
        ]
        summary["timeouts"] = list(pool.map(examine, examples))
        for k in ("pre", "course"):
            summary[k] = {}
            for h, rs in read(k).items():
                c = Counter()
                for row in pool.map(examine, [(k, h, r) for r in rs[:256]]):
                    c.update(row)
                summary[k][h] = dict(c)
        if set(summary["pre"]) != set(HEROES):
            raise ValueError("missing hero")
    Path("results/graph39-guard.json").write_text(encode(summary) + "\n")
    print(summary)


if __name__ == "__main__":
    main(int(sys.argv[1]))
