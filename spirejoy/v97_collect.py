"""Replay the V9.6 grid without dropping public card-reward inputs."""

import fcntl
import json
import shutil
from pathlib import Path
from time import monotonic

from v9_collect import collect, digest, read, weights
from v9_data import decode
from v9_run import done
from v96_run import BLOCK, MODEL, SOURCE, prepare, verify
from v96_run import OUT as PREV

OUT = Path("runs/v97")
SIM = OUT / "build/release/examples/v9"


def verify_replay(old, new):
    if read(old) != read(new) or digest(old.with_suffix(".bin.h")) != digest(
        new.with_suffix(".bin.h")
    ):
        raise ValueError("V9.6 trajectory or value state changed")
    games = read(new)
    indices = {idx: c for g in games[1:] for _, _, _, c, idx in g["picks"]}
    audit = {}
    control = iter(decode(old.with_suffix(".bin")))
    for row in decode(new.with_suffix(".bin")):
        i = row["index"]
        if i in indices:
            if row["dtype"] != 10 or row["is_combat"] or row["a"] != indices[i]:
                raise ValueError("wrong reward row")
            audit[i] = row["a"]
            if not row["sample"]:
                continue
        prev = next(control, None)
        if prev is None or any(
            (v.tobytes() != prev[k].tobytes())
            if hasattr(v, "tobytes")
            else (v != prev[k])
            for k, v in row.items()
        ):
            raise ValueError("original PPO file changed")
    if next(control, None) is not None or audit != indices:
        raise ValueError("incomplete paired replay")
    return len(indices)


def gather():
    if not done(MODEL) or not (PREV / "evaluated").exists():
        raise ValueError("missing control")
    if shutil.disk_usage(OUT).free < 20 * 1024**3:
        raise OSError("insufficient free disk")
    records, plans = prepare()
    tasks = collect(
        OUT / "train",
        weights(SOURCE),
        BLOCK,
        "explore4_all",
        4,
        menus=plans["context"],
        executable=SIM,
    )
    verify(tasks, records, plans["context"])
    n = sum(verify_replay(PREV / "train" / p.name, p) for _, _, p in tasks)
    if n != sum(
        c["decisions"]
        for c in json.loads((PREV / "exposure.json").read_text()).values()
    ):
        raise ValueError("different number of suffix screens")
    return tasks, n


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "gather.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        tasks, n = gather()
        result = {
            "matched_parents": len(tasks),
            "reward_screens": n,
            "seconds": monotonic() - start,
        }
        (OUT / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
