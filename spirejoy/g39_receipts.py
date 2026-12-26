"""Independent event checks from human play. No scoring or policy dependencies on this file."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from g26_eval import STREAM
from g38_receipts import receipts
from g39_design import ARMS
from g39_eval import POLICIES, read
from g39_play import collect
from g39_report import save


def audit(job):
    k, h, r = job
    g = collect(POLICIES[k], h, r["opening"], STREAM)[1]
    if g["picks"] != r["picks"] or ("cap" in g) != bool(r["cap"]):
        raise ValueError("different playback")
    events = set().union(*(receipts(b) for b in g["bosses"].values()))
    for name, field in (
        ("triple", "triple"),
        ("trigger", "discard_auto"),
        ("settled", "discard_payoff"),
    ):
        if (name in events) != bool(r[field]):
            raise ValueError("changed event filter")
    return events


def inspect(k, pool):
    result = {}
    for h, rows in read(k).items():
        field = "triple" if h == "Ironclad" else "discard_auto"
        jobs = [(k, h, r) for r in rows if r[field]]
        c = Counter()
        for evidence in pool.map(audit, jobs):
            c.update(evidence)
        columns = (
            (
                "triple",
                "free_chain",
                "free_chain_win",
                "free_chain_hard_win",
                "free_chain_repeat",
            )
            if h == "Ironclad"
            else (
                "trigger",
                "refill",
                "used",
                "settled",
                "refill_zero",
                "settled_zero",
                "settled_win",
                "settled_hard_win",
                "settled_repeat",
            )
        )
        result[h] = {
            "n": len(rows),
            "replayed": len(jobs),
            **{col: c[col] for col in columns},
        }
    return result


def main(workers):
    with ThreadPoolExecutor(workers) as pool:
        data = {}
        for k in ("root", "joy", "strict", "pre", *ARMS):
            data[k] = inspect(k, pool)
            print(k, data[k], flush=True)
    save("-receipts", data)


if __name__ == "__main__":
    main(int(sys.argv[1]))
