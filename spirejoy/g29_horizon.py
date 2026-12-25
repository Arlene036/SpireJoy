"""Timing audit. Time-window observations never feed actor updates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g28_rollout import collect
from g29_eval import POLICIES, SUBSET, lock, read
from v9_score import raw


def timing(b):
    k = max(t for _, (t, _, _, _) in b["events"])
    x = raw(b, max(1, k), True)
    linked = {t for t, edges in x["edges"].items() if edges}
    extra = {t + 1 for t, value in enumerate(x["extra"]) if value}
    result = Counter(
        fights=1, linked=int(bool(linked)), extra=int(bool(extra)), active_rounds=k
    )
    for cutoff in (3, 8):
        result[f"past_{cutoff}"] = int(k > cutoff)
        for tag, group in [("linked", linked), ("extra", extra)]:
            result[f"{tag}_after_{cutoff}"] = int(any(t > cutoff for t in group))
            result[f"{tag}_only_after_{cutoff}"] = int(
                bool(group) and min(group) > cutoff
            )
    return result


def probe(job):
    key, row = job
    r, g = collect(POLICIES[key], row["hero"], row["opening"], STREAM)
    if any(r[k] != row[k] for k in r) or g["picks"] != row["picks"]:
        raise ValueError("trajectory mismatch")
    total = Counter()
    for b in g["bosses"].values():
        total.update(timing(b))
    return total


def report():
    result = {}
    with ThreadPoolExecutor(4) as pool:
        for key in ("win", "delayed", "immediate", "flat"):
            entry = {"lock": lock(key)}
            for h, rows in read(key).items():
                sample = [r for r in rows if r["opening"] in SUBSET]
                if len(sample) != len(SUBSET):
                    raise ValueError("bad subpanel")
                total = Counter()
                for x in pool.map(probe, [(key, r) for r in sample]):
                    total.update(x)
                entry[h] = dict(total)
            result[key] = entry
            print(key, [entry[h]["fights"] for h in HEROES], flush=True)
    Path("results/graph29-horizon.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    report()
