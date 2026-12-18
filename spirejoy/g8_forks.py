"""Isolate the first graph-induced change, then resume the same greedy policy."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from g5_evidence import trace
from g7_forks import build, run_one, select
from g7_run import legacy
from g8_collect import ARMS, OUT, ROLES, TEST, digest, read, weights, write
from g8_run import BIN, validate
from kg_report import GRAPH, Joy16RewardModel, Pulse, load_vocab, observe_run

EXE = BIN.with_name("fork8")
DEST = OUT / "fork"
STARTS = TEST[::2]
RESULT = Path("results/graph8-fork.json")


def main():
    build("gated8", "fork8")
    src = OUT / "gate"
    if "--follow" in sys.argv:
        for _ in range(2400):
            if (src / "lock.json").exists():
                break
            time.sleep(1)
    validate("gate")
    DEST.mkdir(exist_ok=True)
    head = src / "relation.json"
    info = {
        "actor": list(map(digest, weights(ARMS["gate"]))),
        "head": digest(head),
        "sim": digest(EXE),
        "starts": STARTS,
        "protocol": "first different 0 vs adaptive 4, resume adaptive 4",
    }
    write(DEST / "config.json", info)
    roots = []
    submit = partial(run_one, dest=DEST, exe=EXE, actor=ARMS["gate"], head=head)
    tasks = []
    with ThreadPoolExecutor(6) as pool:
        for s in STARTS:
            for h in ROLES:
                src_file = src / f"{h}-{s}.gz"
                if "--follow" in sys.argv:
                    for _ in range(2400):
                        if src_file.is_file():
                            break
                        time.sleep(1)
                (g,) = read(src_file)
                match = select(g)
                if match is None:
                    continue
                j, y = match
                n = len(g["picks"][j][2])
                roots.append((h, s, n, y))
                tasks.extend(pool.submit(submit, (h, s, g, j, a)) for a in range(n))
        for f in tasks:
            f.result()
    judge = Joy16RewardModel()
    roles = json.loads(GRAPH.read_text())["roles"]
    v = load_vocab()
    out = {
        "inputs": info,
        "runs": len(tasks),
        "columns": ["wins", "high", "reward", "transfer"],
        "results": {},
    }
    for hero in ROLES:
        pulse = Pulse(hero)
        data = []
        caps = 0
        for h, s, n, y in roots:
            if h != hero:
                continue
            scores = []
            for a in range(n):
                (q,) = read(DEST / f"{h}-{s}-{a}.gz")
                caps += int(bool(q.get("cap")))
                witness = trace(legacy(q))["with_transfer"]
                q.pop("kg", None)
                row = observe_run(q, h, "joy16", judge, pulse, v, roles)
                scores.append([row["wins"], row["high"], row["reward"], witness])
            data.append(np.array(scores)[y])
        z = np.asarray(data).reshape(-1, 2, 4)
        delta = z[:, 1, :] - z[:, 0, :]
        out["results"][hero] = {
            "roots": len(z),
            "caps": caps,
            "doses": z.sum(0).tolist(),
            "better": (delta > 1e-7).sum(0).tolist(),
            "worse": (delta < -1e-7).sum(0).tolist(),
        }
    write(RESULT, out)
    print(out["results"])


if __name__ == "__main__":
    main()
