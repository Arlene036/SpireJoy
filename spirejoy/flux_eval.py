"""Evaluate delayed output independently of the frozen high-score criterion.

A necessary condition screens out impossible games. Verify every replay
against the ordinary unobserved log before accepting its extra measurements.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from flux_observe import ROOT
from flux_reward import possible, term, terminal
from flux_trial import DEV, verify
from loom_reward import Loom
from relay_trace import BINARY, examine
from v9_collect import ROLES, digest, read


def measure(role, opening, files, g):
    rule = Loom(role)
    before = rule.terms(g)
    p = rule.base
    replay = g["won"] and any(map(possible, g["bosses"].values()))
    result = {
        "replayed": int(replay),
        "delayed": 0.0,
        "bound": 0,
        "rotated": 0.0,
        "high": int(p.target(g) >= p.reference["cut"]),
        "ordinary": before[1],
        "adjusted": before[1],
        "won": int(g["won"]),
    }
    if replay:
        extra = ["--draft", files[2]] if len(files) == 3 else []
        trace = json.loads(
            subprocess.check_output(
                [BINARY, *files[:2], role, str(opening), "trace-eval", "-", *extra]
            )
        )
        d = term(trace)
        bound = examine(trace, g)
        if bool(d) != bool(bound["bound"]):
            raise ValueError("inconsistent attribution")
        result.update(
            delayed=d,
            bound=bound["bound"],
            rotated=bound["bound_rotated"],
            adjusted=terminal(before, d),
        )
    return result


def summarize(rows):
    return {
        "starts": len(rows),
        "wins": sum(x["won"] for x in rows),
        "replayed": sum(x["replayed"] for x in rows),
        "matched": sum(x["delayed"] > 0 for x in rows),
        "matched_high": sum(x["high"] for x in rows if x["delayed"] > 0),
        "changed": sum(x["adjusted"] > x["ordinary"] for x in rows),
        "damage": sum(x["bound"] for x in rows),
        "rotated": sum(x["rotated"] for x in rows),
        "per_start": {
            k: fmean(x[k] for x in rows) for k in ("ordinary", "delayed", "adjusted")
        },
    }


def collect(label, jobs):
    folder, files = verify(label)
    path = ROOT / ("probe-" + label + ".json")
    meta = [digest(BINARY), *map(digest, files), list(DEV)]
    data = {"config": meta, "rows": {}, "roles": {}}
    if path.exists():
        other = json.loads(path.read_text())
        if other["config"] != meta:
            raise ValueError("different experiment")
        data = other
    for role in ROLES:
        logs = [folder / f"{role}-{seed}.gz" for seed in DEV]
        checks = list(map(digest, logs))
        if role in data["rows"]:
            if [x["trace"] for x in data["rows"][role]] != checks:
                raise ValueError("different trajectories")
            continue

        def one(task, role=role):
            s, f, stamp = task
            (g,) = read(f)
            return dict(trace=stamp, **measure(role, s, files, g))

        with ThreadPoolExecutor(jobs) as pool:
            rows = list(pool.map(one, zip(DEV, logs, checks, strict=True)))
        data["rows"][role] = rows
        data["roles"][role] = summarize(rows)
        print(label, role, data["roles"][role], flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "labels", nargs="+", choices=["relay", "binary", "flux", "instinct", "parent"]
    )
    cli.add_argument("--jobs", type=int, default=1)
    a = cli.parse_args()
    for k in a.labels:
        collect(k, a.jobs)
