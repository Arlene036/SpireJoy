"""One early reward state per independent opening. Replay all actions with matched noise."""

import base64
import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

import g127_play as old
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g56_policy import offset as penalty
from g119_bank import context
from g122_salt import BIN
from joyrm.post127 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g128")
PARENT = old.folder(old.ARMS["joint"])
SPLITS = {"train": range(308100000, 308100512), "hold": range(308500000, 308500128)}
TEST = [s + i for s in (309100000, 309300000, 309500000, 309700000) for i in range(250)]
REPS = 3
BUDGET = 6


def files():
    return {
        str(f): digest(Path(f))
        for f in (
            "GRAPH128_PLAN.md",
            "g128_data.py",
            "g127_play.py",
            "joyrm/post127.py",
            "joyrm/settled30.py",
            "g119_bank.py",
            "g55_bank.py",
            "g56_policy.py",
            "v9_data.py",
            BIN,
            PARENT / "scratch.pt",
            "results/graph127-training.json",
        )
    }


def source():
    u = set(SPLITS["train"]) | set(SPLITS["hold"]) | set(TEST)
    if len(u) != 1640 or u.intersection(old.TEST) or min(u) <= max(old.TEST):
        raise ValueError("overlap")
    if (
        digest(PARENT / "scratch.pt")
        != json.loads(Path("results/graph127-training.json").read_text())["artifacts"][
            "joint"
        ]["tensor"]
    ):
        raise ValueError("wrong parent")
    return {"files": files(), "policy": old.stamp("joint")}


def jobs(part):
    return [(part, h, s) for s in SPLITS[part] for h in HEROES]


def path(job):
    part, h, s = job
    return BASE / part / f"{h}-{s}.z"


def readfile(p):
    return json.loads(zlib.decompress(p.read_bytes()))


def ordinal(s):
    return 1 + 2 * (s % 4)


def trace(h, s, filename, prefix=None, rep=None):
    c, e = old.settings("joint", h, s, False)
    c[0] = BIN
    c[5:7] = ["trace-cal", filename]
    e["SPIRE_TRAIL54"] = "1"
    if prefix is not None:
        u = 128010000 + rep
        e.update(
            SPIRE_PREFIX62=encode(prefix),
            SPIRE_STREAM=str(u),
            SPIRE_SAMPLE122=str(1000000007 * u + s),
        )
    g = json.loads(execute(c, e).stdout)
    n = len(prefix or [])
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != n
        or g["trace54"][:n] != (prefix or [])
        or g["end"] != len(g["trace54"])
    ):
        raise ValueError("replay mismatch")
    return g


def freeze(r):
    return {
        k: {
            "shape": list(v.shape),
            "dtype": v.dtype.str,
            "raw": base64.b64encode(v.tobytes()).decode("ascii"),
        }
        if isinstance(v, np.ndarray)
        else v
        for k, v in r.items()
    }


def thaw(r):
    out = {}
    for k, v in r.items():
        if not isinstance(v, dict):
            out[k] = v
            continue
        if v["dtype"] not in ("<f2", "<f4", "<i2", "<u2", "|u1"):
            raise ValueError("unrecognized field")
        out[k] = (
            np.frombuffer(base64.b64decode(v["raw"], validate=True), dtype=v["dtype"])
            .reshape(v["shape"])
            .copy()
        )
    return out


def sample(g, p, idx, s, rep):
    probes = {j: z for j, i, _, _, _, z, *_ in g["probes51"] if i == idx}
    rng = Random(s * REPS + rep)
    chosen = set(rng.sample(sorted(probes), min(len(probes), BUDGET)))
    items = []
    for r in decode(p):
        if not chosen:
            break
        j = r["index"]
        if j not in chosen:
            continue
        if (
            not r["sample"]
            or not r["is_combat"]
            or g["trace54"][j] != [r["dtype"], r["a"], r["n_classes"]]
        ):
            raise ValueError("invalid combat decision")
        edge = np.zeros((r["n_classes"], 10), dtype=np.float32)
        edge[:, 0] = penalty(probes[j])
        r["edge"] = edge
        items.append(freeze(r))
        chosen.remove(j)
    if chosen:
        raise ValueError("incomplete combat record")
    return items


def collect(job, work):
    part, h, s = job
    meta = {"hero": h, "opening": s, "ordinal": ordinal(s)}
    p = work / "trace"
    base = trace(h, s, p)
    offers = [o for o in base["picks"] if o[0] == 1 and len(o[2]) > 1]
    if len(offers) < ordinal(s):
        return meta | {"status": "missing"}
    act, floor, options, taken, j = offers[ordinal(s) - 1]
    idx = offset(base, j, False)
    row = next(r for r in decode(p) if r["index"] == j)
    n = len(options)
    if (
        row["a"] != taken
        or row["dtype"] != 10
        or list(row["cls_kind"]) != [o[0] for o in options]
        or row["n_classes"] != n
    ):
        raise ValueError("wrong menu")
    row["edge"], prob = context(base, row)
    prefix = base["trace54"][:j]
    ys = []
    steps = []
    capped = 0
    for rep in range(REPS):
        actions = []
        combat = []
        for a in range(n):
            run = trace(h, s, p, [*prefix, [10, a, n]], rep)
            if any(run["bosses"][str(i)] != base["bosses"][str(i)] for i in range(idx)):
                raise ValueError("prior fights changed")
            if "cap" in run:
                capped += 1
                continue
            actions.append(evaluate(run["bosses"], idx, run["won"], act))
            if part == "train":
                combat.append(sample(run, p, idx, s, rep))
        ys.append(actions)
        steps.append(combat)
    meta.update(n=n, at=idx, floor=floor)
    if capped:
        return meta | {"status": "censored", "caps": capped}
    return meta | {
        "status": "complete",
        "row": freeze(row),
        "prob": prob.tolist(),
        "ys": ys,
        "combat": steps,
    }


def one(job):
    p = path(job)
    if not p.exists():
        with TemporaryDirectory() as d:
            record = collect(job, Path(d))
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(zlib.compress(encode(record).encode(), 1))
        tmp.replace(p)
    else:
        record = readfile(p)
    if [record["hero"], record["opening"]] != list(job[1:]):
        raise ValueError("wrong opening")
    return digest(p), record["status"], record.get("n", 0)


def mark(part):
    return BASE / part / "complete.json"


def records(part):
    doc = json.loads(mark(part).read_text())
    if doc["source"] != source():
        raise ValueError("data mismatch")
    for job, sha in zip(jobs(part), doc["hashes"], strict=True):
        p = path(job)
        if digest(p) != sha:
            raise ValueError("corrupt menu")
        yield readfile(p)


def main(part, n):
    start = source()
    root = BASE / part
    root.mkdir(exist_ok=True, parents=True)
    f = root / "origin.json"
    if f.exists() and json.loads(f.read_text()) != start:
        raise ValueError("changed source")
    f.write_text(encode(start))
    counts = Counter()
    hashes = []
    with ProcessPoolExecutor(n) as pool:
        for i, (sha, status, size) in enumerate(pool.map(one, jobs(part)), 1):
            hashes.append(sha)
            counts.update([status])
            counts["options"] += size
            if i % 32 == 0:
                print(part, i, counts, flush=True)
    if source() != start:
        raise ValueError("inputs changed")
    mark(part).write_text(encode({"source": start, "hashes": hashes, "counts": counts}))


if __name__ == "__main__":
    for split in sys.argv[2:]:
        main(split, int(sys.argv[1]))
