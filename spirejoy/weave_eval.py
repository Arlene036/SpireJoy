"""Compare active, passive and repeated-pair evidence against the same greedy traces."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from flux_observe import ROOT as PRIOR
from flux_reward import possible
from loom_reward import Loom
from relay_trace import BINARY, examine
from v9_collect import ROLES, digest, read
from weave_capture import ROOT, save
from weave_reward import observe, terminal
from weave_trial import DEV, verify

LABELS = ("binary", "relay", "flux", "weave")
FIELDS = (
    "bound",
    "fresh",
    "fresh_linked",
    "fresh_active",
    "linked",
    "active",
    "pair",
    "damage",
)


def assess(role, s, files, g, dest=None):
    rule = Loom(role)
    previous = rule.terms(g)
    extended = g["won"] and any(map(possible, g["bosses"].values()))
    if extended:
        data = (
            gzip.decompress(dest.read_bytes())
            if dest is not None and dest.is_file()
            else subprocess.check_output(
                [
                    BINARY,
                    *files[:2],
                    role,
                    str(s),
                    "trace-eval",
                    "-",
                    "--draft",
                    files[2],
                ]
            )
        )
        trace = json.loads(data)
        value, stats = observe(trace, True)
        check = examine(trace, g)
        if check["bound"] != stats["bound"]:
            raise ValueError("mismatched delayed credit")
        if dest is not None and not dest.exists():
            save(dest, data)
    else:
        value, stats = observe(g, False)
    return {
        "won": int(g["won"]),
        "high": int(rule.base.target(g) >= rule.base.reference["cut"]),
        "replayed": int(extended),
        "activity": value,
        "reward": terminal(previous, value),
        "exact_pair": int(stats["pair"] > 0),
        "reused": int(value > 0),
        "mass": {k: stats[k] for k in FIELDS},
    }


def summarize(rows):
    counts = {
        k: sum(r[k] for r in rows)
        for k in ("won", "high", "replayed", "exact_pair", "reused")
    }
    return {
        **counts,
        "starts": len(rows),
        "high_pair": sum(r["high"] * r["exact_pair"] for r in rows),
        "linked_runs": {k: sum(r["mass"][k] > 0 for r in rows) for k in FIELDS},
        "sum": {k: sum(r["mass"][k] for r in rows) for k in FIELDS},
        "per_start": {k: fmean(r[k] for r in rows) for k in ("activity", "reward")},
    }


def collect(label, jobs, *, checker=verify, root=ROOT, dev=DEV):
    folder, files = checker(label)
    # Prior cached traces are checked against the complete ordinary game, too.
    cache = (
        PRIOR / "linked" / label
        if label in LABELS[:3] and dev is DEV
        else root / "linked" / label
    )
    cache.mkdir(parents=True, exist_ok=True)
    result = {
        "roles": {},
        "rows": {},
        "actors": list(map(digest, files)),
        "observer": digest(BINARY),
    }
    for role in ROLES:

        def one(s, role=role):
            (g,) = read(folder / f"{role}-{s}.gz")
            return assess(role, s, files, g, cache / f"{role}-{s}.json.gz")

        with ThreadPoolExecutor(jobs) as pool:
            rows = list(pool.map(one, dev))
        result["roles"][role] = summarize(rows)
        result["rows"][role] = rows
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+", choices=LABELS)
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    for label in args.labels:
        print(label, collect(label, args.jobs)["roles"], flush=True)
