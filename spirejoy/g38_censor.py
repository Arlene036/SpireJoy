"""Preserve all scheduled starts on a turn timeout, retaining the observed prefix and its cap flag."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import STREAM, encode
from g30_rollout import collect
from g34_eval import measurements
from g35_eval import timing
from g36_events import audit
from g38_eval import POLICIES, file, jobs, lock, read, replay


def replay_limit(job):
    try:
        return replay(job)
    except ValueError as e:
        if str(e) != "mismatched windows or capped run":
            raise
    k, h, s = job
    r, g = collect(POLICIES[k], h, s, STREAM)
    if g.get("cap", [None])[0] != "turns" or not r["cap"] or r["won"]:
        raise ValueError("unexpected termination")
    v = measurements(h, r, g)
    v.update(timing(g))
    v.update(audit(g))
    if abs(v["complete_j"] - v["extended"] - v["late_lift"]) > 1e-8:
        raise ValueError("wrong accounting")
    for kind in ("elite", "boss"):
        v["met_" + kind] = int(
            any(b["act"] == 1 and b["room"] == kind for b in g["bosses"].values())
        )
    print(k, h, s, g["cap"], v["floor"], flush=True)
    return v


def recover(k, workers, replicate):
    dest = file(k, replicate)
    if dest.exists():
        read(k, replicate)
        return
    temp = dest.with_suffix(".tmp")
    signature = lock(k)
    ordered = jobs(k, replicate)
    if not temp.exists():
        temp.write_text(encode(signature) + "\n")
    with temp.open() as f:
        if json.loads(next(f)) != signature:
            raise ValueError("incompatible run")
        completed = [json.loads(line) for line in f]
    if ordered[: len(completed)] != [
        (k, row["hero"], row["opening"]) for row in completed
    ]:
        raise ValueError("different evaluation starts")
    with ThreadPoolExecutor(workers) as pool, temp.open("a") as f:
        for n, v in enumerate(
            pool.map(replay_limit, ordered[len(completed) :]), 1 + len(completed)
        ):
            print(encode(v), file=f)
            if n % 500 == 0:
                print(k, n, flush=True)
    if signature != lock(k):
        raise ValueError("actor changed")
    temp.replace(dest)
    read(k, replicate)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        for confirm in (False, True):
            recover(key, int(sys.argv[1]), confirm)
