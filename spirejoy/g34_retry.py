"""Simulator-only combat restart diagnostic. Never used in reported policy tests."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_rollout import outcome
from g33_design import PRE
from g34_build import BIN
from v8_collect import digest

OUT = Path("runs/g34")
STARTS = range(124010000, 124010128)


def one(hero, s, n, policy=PRE):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(policy / "edges.json"),
        SPIRE_RETRY34=str(n),
    )
    g = json.loads(
        subprocess.check_output(
            [
                BIN,
                policy / "build.e2ew",
                policy / "combat.e2ew",
                hero,
                str(s),
                "cal",
                "-",
            ],
            env=env,
            timeout=180,
        )
    )
    if set(g["retry"]) != set(g["bosses"]) or any(
        sol != g["bosses"][key]["cleared"]
        or not 1 <= attempt <= n
        or j != (attempt - 1 if sol else 0)
        for key, (attempt, j, sol) in g["retry"].items()
    ):
        raise ValueError("retry replay mismatch")
    return g


def job(args):
    h, s = args
    base = collect(PRE, h, s, STREAM)[1]
    factual = one(h, s, 1)
    if any(factual[k] != base[k] for k in base):
        raise ValueError("failed one-attempt control")
    out = {}
    for n, g in ((1, factual), (12, one(h, s, 12))):
        if "cap" in g:
            raise ValueError("cap")
        r = outcome(g)
        attempts = list(g["retry"].values())
        out[str(n)] = {
            "won": r["won"],
            "act1": int(r["acts"] >= 1),
            "act2": int(r["acts"] >= 2),
            "joy": r["joy"],
            "floor": g["floor"],
            "fights": len(attempts),
            "attempts": sum(v[0] for v in attempts),
            "rescues": sum(v[1] > 0 for v in attempts),
        }
    return h, s, out


def main(workers):
    keys = [(h, s) for s in STARTS for h in HEROES]
    with ThreadPoolExecutor(workers) as pool, (OUT / "retry.jsonl").open("x") as file:
        for i, v in enumerate(pool.map(job, keys), 1):
            print(encode(v), file=file, flush=True)
            if i % 32 == 0:
                print(i, flush=True)
    rows = list(map(json.loads, (OUT / "retry.jsonl").read_text().splitlines()))
    if [(h, s) for h, s, _ in rows] != keys:
        raise ValueError("incomplete panel")
    data = {"n": len(STARTS), "parent": identity(PRE), "binary": digest(BIN)}
    for h in HEROES:
        data[h] = {}
        for n in ("1", "12"):
            group = [r[n] for role, _, r in rows if role == h]
            data[h][n] = {k: sum(v[k] for v in group) for k in group[0]}
        print(h, data[h])
    Path("results/graph34-retry.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
