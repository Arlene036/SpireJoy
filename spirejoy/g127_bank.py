"""Rebuild each archived draft decision and record the complete legal outcome grid."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g126_collect as old
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from joyrm.post127 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g127")
ROOT = BASE / "grid"
MARK = ROOT / "complete.json"
REPS = 3
TEST = [s + i for s in (307100000, 307300000, 307500000, 307700000) for i in range(250)]


def locks():
    m = json.loads(old.MARK.read_text())
    if old.locks() != m["origin"] or set(TEST) & (
        set(old.TEST + old.parent.TEST)
        | {t["opening"] for f in ("hold", "train") for t in old.entries(f)}
    ):
        raise ValueError("stale parent or overlap")
    return {
        str(p): digest(Path(p))
        for p in (
            old.BIN,
            old.MARK,
            "GRAPH127_PLAN.md",
            "g127_bank.py",
            "joyrm/post127.py",
            "joyrm/settled30.py",
            "g55_bank.py",
            "v9_data.py",
        )
    }


def path(t, d, i):
    return ROOT / (old.stem(t, d, i).stem + ".json")


def sweep(x, j, seq, r):
    t = x["origin"]
    h, s = t["hero"], t["opening"]
    d, i = x["trial"]
    c, e = old.parent.settings("joint", h, s, False)
    c[0] = old.BIN
    typ, _, n = x["prefix"][j]
    stream = 127000000000 + (d * old.REPS + i) * 100000 + j
    with TemporaryDirectory() as w:
        p = Path(w) / "data"
        c[5:7] = ["sweep", p, str(j)]
        e.update(
            SPIRE_TRAIL54="1",
            SPIRE_PREFIX62=encode(x["prefix"][:j]),
            SPIRE_FORK53="10",
            SPIRE_REPS53=str(REPS),
            SPIRE_STREAM=str(stream),
            SPIRE_SAMPLE122=str(1000000007 * (stream % 1000000000) + s),
        )
        base, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(decode(p))
    idx = offset(base, j, False)
    act = next(y[0] for y in base["picks"] if y[4] == j)
    if (
        typ != 10
        or n < 2
        or row["index"] != j
        or base["restart62"] != j
        or base["trace54"][:j] != x["prefix"][:j]
        or idx < t["first"]
        or any(not np.array_equal(row[k], r[k]) for k in r if k != "a")
        or next(y[4] for y in base["kg"] if y[0] == j) != seq
        or any(x["events"][str(f)] != base["bosses"][str(f)] for f in range(idx))
        or [y["fork"] for y in arms]
        != [[j, act, u, v, n] for u in range(REPS) for v in range(n)]
        or any(y["retry"] or y["practice"] or y["restart62"] for y in arms)
        or any(base[k] != arms[row["a"]][k] for k in ("won", "floor", "deck", "bosses"))
        or any(
            y["bosses"][str(f)] != base["bosses"][str(f)]
            for y in arms
            for f in range(idx)
        )
    ):
        raise ValueError(("unmatched menu", h, s, d, i, j, idx))
    if any("cap" in y for y in arms):
        return {"j": j, "cap": True, "n": n}
    z = [evaluate(y["bosses"], idx, y["won"], act) for y in arms]
    return {
        "j": j,
        "n": n,
        "act": act,
        "at": idx,
        "ys": np.array(z).reshape(REPS, n, 8).tolist(),
    }


def one(job):
    src, code = job
    if digest(src) != code:
        raise ValueError("changed branch")
    dst = ROOT / src.name.replace(".z", ".json")
    if dst.is_file():
        return digest(dst), len(json.loads(dst.read_text()))
    x = old.load(src.with_suffix(".bin"))
    z = []
    if x["cap"] is None and x["draft"]:
        edges = dict(x["draft"])
        for r in decode(src.with_suffix(".bin")):
            if r["dtype"] == 10 and r["n_classes"] > 1:
                j = r["index"]
                z.append(sweep(x, j, edges[j], r))
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(encode(z))
    tmp.replace(dst)
    return digest(dst), len(z)


def jobs():
    codes = {
        v
        for row in json.loads(old.MARK.read_text())["hashes"]
        for group in row
        for v in group
    }
    items = [(p, digest(p)) for p in sorted(old.ROOT.glob("*.z"))]
    if len(items) != len(codes) or codes != {v for _, v in items}:
        raise ValueError("changed records")
    return items


def main(n):
    ROOT.mkdir(parents=True, exist_ok=True)
    source = locks()
    origin = ROOT / "origin.json"
    if origin.exists() and json.loads(origin.read_text()) != source:
        raise ValueError("different inputs")
    origin.write_text(encode(source))
    items = jobs()
    files = {}
    total = 0
    with ProcessPoolExecutor(n) as pool:
        for ix, ((p, _), (v, count)) in enumerate(
            zip(items, pool.map(one, items), strict=True), 1
        ):
            files[p.stem] = v
            total += count
            if ix % 100 == 0:
                print(ix, len(items), total, flush=True)
    expected = json.loads(Path("results/graph126-training.json").read_text())["epochs"][
        0
    ]["rows"]["draft"]
    if total != expected or locks() != source:
        raise ValueError("missing menus")
    MARK.write_text(encode({"source": source, "records": files}))
    print(len(files), total, "complete")


if __name__ == "__main__":
    main(int(sys.argv[1]))
