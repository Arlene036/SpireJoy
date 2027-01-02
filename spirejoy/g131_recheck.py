"""Post hoc replication of each held draft with at least one winning continuation."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import g131_fork as fork
import g131_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g122_salt import BIN
from joyrm.post127 import evaluate
from v8_collect import digest

N = 32
ACTORS = (*fork.POLICIES, "mixed")


def replicate(job):
    actor, h, s, i = job
    m = fork.src.read(fork.src.entry(("hold", h, s)))["menus"]["draft"]
    j = len(m["cut"])
    n = m["row"]["n_classes"]
    cmd, e = play.settings(actor, h, s, False)
    cmd[0] = BIN
    stream = 131650000 + i
    e.update(
        SPIRE_PREFIX62=encode(m["cut"]),
        SPIRE_REPS53="1",
        SPIRE_FORK53=str(m["row"]["dtype"]),
        SPIRE_STREAM=str(stream),
        SPIRE_SAMPLE122=str(1000000007 * stream + s),
        SPIRE_TRAIL54="1",
    )
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "trace", str(j)]
        b, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
    a = b["trace54"][j][1]
    if (
        b["trace54"][:j] != m["cut"]
        or b["restart62"] != j
        or next(x[:3] for x in b["picks"] if x[4] == j) != m["options"]
        or [r["fork"] for r in arms] != [[j, 2, 0, k, n] for k in range(n)]
        or any(b[k] != arms[a][k] for k in ("won", "deck", "floor", "bosses"))
    ):
        raise ValueError("invalid replication")
    sample = []
    for k, r in enumerate(arms):
        if r["restart62"] or r["retry"] or r["practice"] or "cap" in r:
            raise ValueError("invalid outcome")
        idx = m["idx"]
        if any(r["bosses"][str(z)] != b["bosses"][str(z)] for z in range(idx)):
            raise ValueError("changed prior")
        y = evaluate(r["bosses"], idx, r["won"], 2)
        sample.append(Counter(trials=1, chosen=int(a == k), advanced=y[7], won=y[6]))
    return sample


def report(workers):
    v = vocab()
    cases = []
    with ProcessPoolExecutor(workers) as pool:
        for r in fork.records("hold"):
            if r["tag"] != "draft" or not r["values"][..., 6].any():
                continue
            h, s = r["hero"], r["opening"]
            m = fork.src.read(fork.src.entry(("hold", h, s)))["menus"]["draft"]
            opts = [name(v[t][1]) if k == 17 else "skip" for k, t in m["options"][2]]
            case = {
                "hero": h,
                "initial_wins": r["values"][..., 6].sum(axis=1).astype(int).tolist(),
                "options": opts,
            }
            for actor in ACTORS:
                rows = [Counter() for _ in opts]
                for trial in pool.map(replicate, ((actor, h, s, i) for i in range(N))):
                    for total, item in zip(rows, trial, strict=True):
                        total.update(item)
                case[actor] = rows
                print(actor, rows, flush=True)
            cases.append(case)
    doc = {
        "cases": cases,
        "hold": digest(fork.mark("hold")),
        "runner": digest(BIN),
        "actors": {a: play.stamp(a) for a in ACTORS},
        "streams": N,
    }
    Path("results/graph131-recheck.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    report(int(sys.argv[1]))
