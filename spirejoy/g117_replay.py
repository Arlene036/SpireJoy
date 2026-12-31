"""Repeated blinded self-play from the same fight, with outcomes joined by action index."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g117_encounters import BASE, path, records, run, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

N = 6
MODES = ("standard", "cold", "reserve", "saving", "net")


def measure(row, g):
    j = row["first"]
    b = g["bosses"][str(j)]
    axis = credit(b, limit=window(b, True))[0]
    next_fights = [g["bosses"][str(t)] for t in range(j, min(j + 3, len(g["bosses"])))]
    return {
        "clear": int(b["cleared"]),
        "joy": scalar(axis),
        "axes": axis,
        "three": int(g["won"] or sum(x["cleared"] for x in next_fights) == 3),
        "act2": int(
            any(
                x["act"] == 2 and x["room"] == "boss" and x["cleared"]
                for x in g["bosses"].values()
            )
        ),
        "won": int(g["won"]),
        "cap": int("cap" in g),
    }


def replay(task):
    row, mode, i, folder, actor = task
    root = folder / f"{row['opening']}-{row['first']}-{mode}-{i}"
    f = root.with_suffix(".json")
    if not f.exists():
        capture = folder.name == "train"
        dst = root.with_suffix(".bin") if capture else None
        stream = (117100000 if capture else 117200000) + i
        g = run(row, stream, mode, dst, actor)
        out = measure(row, g)
        if capture:
            p = [(t[0], t[5]) for t in g["probes51"] if t[1] == row["first"]]
            if any(len(m) != 3 for _, m in p):
                raise ValueError("incorrect blindfold count")
            out.update(file=str(dst), data=digest(dst), offsets=p)
        f.with_suffix(".tmp").write_text(encode(out))
        f.with_suffix(".tmp").replace(f)
    return json.loads(f.read_text())


def gather(split, modes, n, actor=None, labels=None, name=None):
    rows = records(split)
    folder = BASE / (name or split)
    folder.mkdir(exist_ok=True)
    signature = {
        "code": digest(Path(__file__)),
        "bank": digest(path(split)),
        "actors": labels or [stamp(k) for k in ("control", "control_net")],
        "n": N,
    }
    lock = folder / "signature"
    if not lock.exists():
        if not n or list(folder.iterdir()):
            raise ValueError("missing provenance")
        lock.write_text(encode(signature))
    if json.loads(lock.read_text()) != signature:
        raise ValueError("changed replay inputs")

    def jobs():
        for r in rows:
            for i in range(N):
                for mode in modes:
                    yield r, mode, i, folder, actor

    if n:
        with ThreadPoolExecutor(n) as pool:
            for j, _ in enumerate(pool.map(replay, jobs()), 1):
                if j % 250 == 0:
                    print(split, j, flush=True)
    out = []
    for r in rows:
        prefix = f"{r['opening']}-{r['first']}-"
        d = {
            k: [
                json.loads((folder / f"{prefix}{k}-{i}.json").read_text())
                for i in range(N)
            ]
            for k in modes
        }
        out.append((r, d))
    return out


if __name__ == "__main__":
    for split in sys.argv[2:]:
        data = gather(
            split, ("standard",) if split == "train" else MODES, int(sys.argv[1])
        )
        print(split, len(data), flush=True)
