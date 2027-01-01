"""After evaluation, replay legal options for every run that took a monitored card."""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g124_opportunity as prior
from g26_eval import encode
from g125_play import NEW, file, read, settings
from v8_collect import digest

OUT = Path("results/graph125-opportunity.json")


def one(job):
    with patch.object(prior, "settings", settings):
        return prior.one(job)


def report(k, pool):
    data = read(k)
    cards = set(prior.CARDS)
    jobs = [
        (k, r, cards)
        for rows in data.values()
        for r in rows
        if r["usage"].keys() & cards
    ]
    out = {t: Counter() for t in cards}
    for flags in pool.map(one, jobs):
        for t, z in flags.items():
            out[t].update(z)
            out[t].update(
                legal_no_play=int("legal" in z and "played" not in z),
                drew_no_legal=int("drew" in z and "legal" not in z),
            )
    for t in cards:
        for a, b in [("picked", "picked"), ("played", "play")]:
            if out[t][a] != sum(b in r["usage"].get(t, []) for _, r, _ in jobs):
                raise ValueError("different denominator")
    return {"records": digest(file(k)), "data": out}


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        results = {k: report(k, pool) for k in ("parent", *NEW)}
    results["code"] = {
        f: digest(Path(f))
        for f in ("g125_opportunity.py", "g124_opportunity.py", "g125_play.py")
    }
    OUT.write_text(encode(results) + "\n")
