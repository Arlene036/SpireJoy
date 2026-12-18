"""Compare the first altered choice, then return to the same frozen joint policy."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from g5_evidence import trace
from g7_forks import run_one
from g7_run import legacy
from g9_collect import ROLES, digest, read, weights, write
from g10_pairs import first_change
from g11_eval import wait_for
from g12_first import EXE
from g13_run import ARMS, OUT, TEST
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run

DEST = OUT / "first"
RESULT = Path("results/graph13-first.json")
N = 24


def selected(role, other):
    chosen = []
    for seed in TEST:
        rows = []
        for k in ("amp", other):
            f = OUT / k / f"{role}-{seed}.gz"
            wait_for(f)
            rows.append(read(f)[0])
        a, b = rows
        j = first_change(a, b)
        if j is not None:
            chosen.append((role, seed, a, j, b["picks"][j][3]))
        if len(chosen) == N:
            break
    return chosen


def probe(jobs, other):
    folder = DEST / other
    folder.mkdir(exist_ok=True, parents=True)
    head = OUT / "amp" / "relation.json"
    wait_for(head)
    if (
        digest(EXE)
        != json.loads(Path("results/graph12-first.json").read_text())["off"]["plan"][
            "sim"
        ]
    ):
        raise ValueError("unexpected replay engine")
    protocol = {
        "actor": list(map(digest, weights(ARMS["amp"]))),
        "relation": digest(head),
        "sim": digest(EXE),
        "panel": TEST,
        "selection": "First disagreement, first N per hero in panel order",
        "max_each": N,
        "continuation": "amp",
    }
    alternative = OUT / other / "relation.json"
    wait_for(alternative)
    protocol.update(other=other, other_hash=digest(alternative))
    write(folder / "lock.json", protocol)
    runner = partial(run_one, dest=folder, exe=EXE, actor=ARMS["amp"], head=head)
    cohort = [q for role in ROLES for q in selected(role, other)]
    with ThreadPoolExecutor(jobs) as pool:
        list(
            pool.map(
                runner,
                [
                    (h, s, g, j, a)
                    for h, s, g, j, _ in cohort
                    for a in range(len(g["picks"][j][2]))
                ],
            )
        )
    judge = Joy16RewardModel()
    roles = json.loads(GRAPH.read_text())["roles"]
    vocab = load_vocab()
    report = {h: Counter() for h in ROLES}
    for h, s, g, j, b in cohort:
        item = report[h]
        pulse = Pulse(h)
        scores = []
        _, _, opts, a, _ = g["picks"][j]
        for choice in range(len(opts)):
            (x,) = read(folder / f"{h}-{s}-{choice}.gz")
            if x.get("cap"):
                raise ValueError("capped")
            witness = trace(legacy(x))["with_transfer"]
            x.pop("kg")
            row = observe_run(x, h, "joy16", judge, pulse, vocab, roles)
            scores.append(
                {k: row[k] for k in ("wins", "high", "reward")} | {"transfer": witness}
            )
        item.update(
            roots=1,
            options=len(scores),
            all_win=int(all(q["wins"] for q in scores)),
            all_high=int(all(q["high"] for q in scores)),
            any_high=int(any(q["high"] for q in scores)),
            alternative_high=int(
                not scores[a]["high"] and any(q["high"] for q in scores)
            ),
        )
        for name in scores[a]:
            x, y = scores[a][name], scores[b][name]
            item.update(
                {
                    name + "_original": x,
                    name + "_swapped": y,
                    name + "_better": int(x > y),
                    name + "_worse": int(x < y),
                }
            )
    print(other, report, flush=True)
    return {"plan": protocol, "roles": report}


if __name__ == "__main__":
    write(RESULT, probe(int(sys.argv[1]), "aoff"))
