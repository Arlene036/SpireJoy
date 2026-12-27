"""Hold out openings and branch on the Joy-only prefix plus one-turn guard search."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g53_screen import execute
from g55_bank import offset as first_fight
from g55_bank import pay
from g56_policy import offset, path, setup
from g58_policy import BASE, hashes
from v8_collect import digest
from v9_data import decode

PANEL = BASE / "panel"
SEEDS = range(156400000, 156400128)
REPS = 2


def source():
    return {
        "parent": identity(path("wide", 64)),
        "code": digest(Path(__file__)),
        "training": hashes(),
    }


def tasks():
    return [(h, s, t) for s in SEEDS for h in HEROES for t in ("draft", "combat")]


def loc(task):
    h, s, k = task
    return PANEL / f"{h}-{s}-{k}.npz"


def collect(task):
    h, s, kind = task
    dest = loc(task)
    combat = kind == "combat"
    if dest.exists():
        return digest(dest)
    with TemporaryDirectory(dir=PANEL) as tmp:
        file = Path(tmp) / "trace"
        cmd, env = setup(path("wide", 64), h, s, STREAM, "guard")
        cmd[5:7] = ["sweep", file]
        env.update(
            SPIRE_FORK53="1,2" if combat else "10",
            SPIRE_REPS53=str(REPS),
            SPIRE_TRAIL54="1",
        )
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        if any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid search")
        if any("cap" in x for x in [g, *arms]):
            return "cap"
        if not arms:
            if any(
                c > 1 and t in ((1, 2) if combat else (10,)) for t, _, c in g["trace54"]
            ):
                raise ValueError("missing menu")
            return "none"
        j, act, _, _, n = arms[0]["fork"]
        row = next(x for x in decode(file) if x["index"] == j)
        if (
            row["n_classes"] != n
            or bool(row["is_combat"]) != combat
            or [x["fork"] for x in arms]
            != [[j, act, u, i, n] for u in range(REPS) for i in range(n)]
            or any(
                g[k] != arms[row["a"]][k] for k in ("won", "bosses", "floor", "deck")
            )
        ):
            raise ValueError("counterfactual mismatch")
        f = first_fight(g, j, combat)
        if any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for x in arms for i in range(f)
        ):
            raise ValueError("earlier battle changed")
        if combat:
            probe = next(x for x in g["probes51"] if x[0] == j)
            row["bonus"] = offset(probe[5])
        else:
            row["edge"] = next(x[4] for x in g["kg"] if x[0] == j)
        future = np.asarray([pay(x, f) for x in arms]).reshape(REPS, n, -1)
        p = Path(tmp) / "save.npz"
        np.savez_compressed(p, task=encode(task), returns=future, **row)
        p.replace(dest)
        return digest(dest)


def rows():
    meta = json.loads((PANEL / "complete.json").read_text())
    if meta["source"] != source():
        raise ValueError("wrong panel")
    for t, d in zip(tasks(), meta["files"], strict=True):
        if d in ("cap", "none"):
            continue
        if digest(loc(t)) != d:
            raise ValueError("changed panel")
        with np.load(loc(t)) as x:
            r = {k: v.item() if v.ndim == 0 else v for k, v in x.items()}
            if r.pop("task") != encode(t):
                raise ValueError("wrong task")
            yield dict(r, hero=t[0], kind=t[-1])


def main(n):
    PANEL.mkdir(exist_ok=True)
    src = source()
    lock = PANEL / "origin.json"
    if lock.exists() and json.loads(lock.read_text()) != src:
        raise ValueError("changed panel inputs")
    lock.write_text(encode(src))
    got = []
    with ProcessPoolExecutor(n) as pool:
        for i, d in enumerate(pool.map(collect, tasks()), 1):
            got.append(d)
            if not i % 64:
                print(i, got.count("none"), got.count("cap"), flush=True)
    if src != source():
        raise ValueError("source changed")
    (PANEL / "complete.json").write_text(encode({"source": src, "files": got}))


if __name__ == "__main__":
    main(int(sys.argv[1]))
