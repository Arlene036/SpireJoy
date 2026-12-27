"""Training example only. Audit every draft with the original and four fresh continuations."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode, identity
from g53_screen import execute
from g62_expand import setup
from g62_policy import BASE
from g62_schedule import get, schedule, tasks
from joyrm.settled30 import evaluate
from pulse_reward import Pulse
from v8_collect import digest

N = 5


def simulate(job):
    task, menu, ref = job
    folder, h, s, u, cut, _, _ = task
    act, _, opts, a, j = menu
    (skip,) = [i for i, x in enumerate(opts) if x[0] == 18]
    cmd, env = setup(folder, h, s, u, "unit", cut)
    env.update(SPIRE_FORK53="10", SPIRE_REPS53=str(N))
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "rows", str(j)]
        raw, *branches = map(json.loads, execute(cmd, env).stdout.splitlines())
    n = len(opts)
    if (
        cut
        or not raw["won"]
        or raw["picks"] != ref["picks"]
        or raw["bosses"] != ref["bosses"]
        or [r["fork"] for r in branches]
        != [[j, act, v, i, n] for v in range(N) for i in range(n)]
        or any(branches[a][k] != raw[k] for k in ("deck", "won", "floor", "bosses"))
    ):
        raise ValueError("failed menu replay")
    if skip == a:
        raise ValueError("not an all-take example")

    def scores(r):
        if r["retry"] or r["practice"] or ("cap" in r and r["cap"][0] != "turns"):
            raise ValueError("bad trajectory")
        pulse = 0
        if r["won"]:
            final = {
                k: v
                for k, v in r["bosses"].items()
                if v["act"] == 3 and v["room"] == "boss"
            }
            if len(final) != 2:
                raise ValueError("missing bosses")
            p = Pulse(h)
            pulse = int(p.target({"won": True, "bosses": final}) >= p.reference["cut"])
        return [
            int(r["won"]),
            pulse,
            evaluate(r, full=True)["joy"],
            r["floor"],
            len(r["deck"]),
            int("cap" in r),
        ]

    return {
        "act": act,
        "taken": a,
        "skip": skip,
        "arms": [[scores(r) for r in branches[v * n : (v + 1) * n]] for v in range(N)],
    }


def main(n):
    src = Path("results/graph62-first.json")
    d = json.loads(src.read_text())
    actor = BASE / "first"
    task = tasks("open", actor, schedule(get()), d["batch"] - 1)[d["task"]]
    folder, h, s, u, cut, _, _ = task
    c, e = setup(folder, h, s, u, "unit", cut)
    ref = json.loads(execute(c, e).stdout)
    if (
        d["model"] != identity(actor)
        or not ref["won"]
        or d["J"] != evaluate(ref, full=True)["joy"]
    ):
        raise ValueError("wrong trajectory")
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(simulate, [(task, x, ref) for x in ref["picks"]]))
    out = {
        "source": digest(Path(__file__)),
        "first": digest(src),
        "fields": ["W", "Pulse", "J", "floor", "size", "cap"],
        "reps": N,
        "rows": rows,
    }
    Path("results/graph62-path.json").write_text(encode(out) + "\n")
    for i in range(1, 4):
        a = [r for r in rows if r["act"] == i]
        for group in ("taken", "skip"):
            x = [v[r[group]] for r in a for v in r["arms"][1:]]
            print(
                i,
                group,
                len(x),
                sum(v[0] for v in x),
                sum(v[1] for v in x),
                round(sum(v[2] for v in x) / len(x), 4),
            )


if __name__ == "__main__":
    main(int(sys.argv[1]))
