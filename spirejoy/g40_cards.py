"""Post-training held-out audits only. Treat rare draws as opportunities, not labels."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from g39_cards import PAIRS, row
from g40_eval import POLICIES, read
from g40_report import save
from g40_restart import NEW
from g40_restart import read as fresh


def main(keys, n):
    policies = NEW | POLICIES
    dest = {}
    with ThreadPoolExecutor(n) as pool:
        for k in keys:
            rows = (
                fresh(k)["Silent"]
                if k in NEW
                else [r for p in (False, True) for r in read(k, p)["Silent"]]
            )
            if len(rows) != 2000:
                raise ValueError("wrong number of openings")
            jobs = [(policies[k], r) for r in rows if set(PAIRS) & set(r["usage"])]
            d = {c: Counter() for c in PAIRS}
            for result in pool.map(row, jobs):
                for c, counts in result.items():
                    d[c].update(counts)
            dest[k] = d
            print(k, d, flush=True)
    save("-cards" if keys != list(NEW) else "-cards-restart", dest)


if __name__ == "__main__":
    main(list(NEW) if sys.argv[1] == "restart" else list(POLICIES), int(sys.argv[2]))
