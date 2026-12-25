"""Independent first-decision replay of the original actor, greedy and new samples."""

import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_build import BIN
from v8_collect import digest

PRE = Path("runs/g31/joint/step64")
OUT = Path("runs/g32")
CHECK = range(122000000, 122000256)


def validate(g, count):
    rooms = {k for k, x in g["bosses"].items() if x["room"] in ("elite", "boss")}
    if rooms != set(g["practice"]):
        raise ValueError("missing hard encounter")
    for k, trials in g["practice"].items():
        b = g["bosses"][k]
        if len(trials) != count or trials[0][2:] != [
            b["cleared"],
            b["events"],
            b["observed"],
        ]:
            raise ValueError("factual combat mismatch")


def episode(policy, h, s, n=8):
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_VERIFY32="1",
        SPIRE_REHEARSE=str(n),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    env.pop("SPIRE_SIDE32", None)
    blob = subprocess.check_output(
        [BIN, policy / "build.e2ew", policy / "combat.e2ew", h, str(s), "cal", "-"],
        env=env,
        timeout=120,
    )
    g = json.loads(blob)
    validate(g, n)
    return g


def probe(job):
    h, s = job
    g = episode(PRE, h, s)
    batches = g.pop("practice")
    if g != collect(PRE, h, s, STREAM)[1]:
        raise ValueError("extra attempts changed natural run")
    out = Counter(runs=1)
    for k, trial in batches.items():
        b = g["bosses"][k]
        r = b["room"]
        v = [int(y[2]) for y in trial]
        lost = 1 - v[0]
        out.update(
            {
                r: 1,
                r + "_act1": int(b["act"] == 1),
                r + "_won": v[0],
                r + "_greedy": v[1],
                r + "_lost_greedy": lost * v[1],
                r + "_lost_rescue": lost * max(v[2:]),
                r + "_stuck": int(not max(v)),
                r + "_unstable": v[0] * (1 - min(v[2:])),
                r + "_resample": sum(v[2:]),
            }
        )
    return out


def main():
    out = {"model": identity(PRE), "binary": digest(BIN), "attempts": 8}
    with ThreadPoolExecutor(6) as pool:
        for h in HEROES:
            out[h] = sum(pool.map(probe, [(h, s) for s in CHECK]), Counter())
            print(h, out[h], flush=True)
    Path("results/graph32-probe.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
