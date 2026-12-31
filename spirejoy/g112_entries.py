"""Cross combat and build at the same first Act 2 turn. No reset contributes to full-run results."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g111_rescue import settings, stamp
from g112_bank import BASE, file, load, start_key
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

PILOT = ("net", "blend", "cold", "saving", "wide")
RECORD = ("saving", "wide")
REPS = {"train": 1, "hold": 4}


def tune(e, k):
    if k not in PILOT:
        raise ValueError("unknown setting")
    if k == "net":
        e["SPIRE_BLIND51"] = "0,4,30,110,130,150,35,4"
    if k in ("saving", "wide"):
        e["SPIRE_BLIND51"] = f"3,{12 if k == 'wide' else 4},30,110,1001,150,35,4"
    if k in ("cold", "saving", "wide"):
        e["SPIRE_FAMILIES60"] = "0.30,1,1"


def target(k, s):
    return BASE / "archive" / f"{k}-{s}.bin"


def trace(k, s, tmp, g, n):
    probes = {x[0]: x for x in g["probes51"]}
    tags = []
    for v in decode(tmp):
        if not v["is_combat"] or v["n_classes"] < 2:
            continue
        j = v["index"]
        _, idx, _, t, act, values, _, _ = probes.pop(j)
        f = g["bosses"][str(idx)]
        if (
            j < n
            or t != v["dtype"]
            or act != f["act"]
            or len(values) != 3
            or any(len(z) != v["n_classes"] for z in values)
        ):
            raise ValueError("invalid teacher row")
        tags.append([j, act, int(f["cleared"])])
    if probes or not tags:
        raise ValueError("missing logits")
    tmp.replace(target(k, s))
    return {"tags": tags, "data": digest(target(k, s))}


def simulate(job, actor=None):
    split, k, r, i = job
    h, s, n = r["hero"], r["opening"], len(r["cut"])
    if actor is None:
        c, e = settings("blend", h, s, False)
        tune(e, k)
    else:
        c, e = actor(k, h, s, False)
    e.update(
        SPIRE_STREAM=str((112010000 if split == "train" else 112020000) + i),
        SPIRE_PREFIX62=encode(r["cut"]),
        SPIRE_TRAIL54="1",
    )
    record = split == "train" and k in RECORD
    if record:
        tmp = target(k, s).with_suffix(".part")
        c[5:7] = ["trace-cal", tmp]
    g = json.loads(execute(c, e).stdout)
    bs = g["bosses"]
    all_fights = [bs[str(j)] for j in range(r["first"], len(bs))]
    if (
        g["trace54"][:n] != r["cut"]
        or g["restart62"] != n
        or g["practice"]
        or g["retry"]
        or g["end"] != len(g["trace54"])
        or start_key(all_fights[0]) != r["key"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError((h, s, "different entry state"))
    won = int(g["won"])
    j = [scalar(credit(f, limit=window(f, True))[0]) for f in all_fights]
    b = [f for f in all_fights if f["act"] == 2]
    clear = sum(f["cleared"] for f in b)
    out = {
        "hero": h,
        "opening": s,
        "rep": i,
        "cap": int("cap" in g),
        "won": won,
        "first": int(b[0]["cleared"]),
        "three": int(clear >= 3),
        "clears": clear,
        "reached": int(any(f["room"] == "boss" for f in b)),
        "passed": int(any(f["room"] == "boss" and f["cleared"] for f in b)),
        "first_j": j[0],
        "act_j": sum(j[: len(b)]) / len(b),
        "earned": sum(
            x
            for x, f in zip(j, all_fights, strict=True)
            if f["act"] == 2 and f["cleared"]
        ),
        "loss": next((f["room"] for f in b if not f["cleared"]), "none"),
        "steps": g["end"] - n,
    }
    if record:
        out.update(trace(k, s, tmp, g, n))
    return out


def path(split, k):
    return BASE / f"{split}-{k}.json"


def collect(split, k, workers=None, actor=None, lock=None):
    p = path(split, k)
    rows = load(split)
    jobs = [
        (split, k, r, i) for h in HEROES for r in rows[h] for i in range(REPS[split])
    ]
    key = {
        "version": digest(Path("g112_entries.py")),
        "input": digest(file(split)),
        "k": k,
        "actor": stamp("blend") if lock is None else lock,
    }
    if workers and not p.exists():
        (BASE / "archive").mkdir(exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            ans = list(pool.map(lambda job: simulate(job, actor), jobs))
        p.write_text(encode([key, ans]))
    meta, ans = json.loads(p.read_text())
    if meta != key or any(
        (a["hero"], a["opening"], a["rep"]) != (r["hero"], r["opening"], i)
        for (_, _, r, i), a in zip(jobs, ans, strict=True)
    ):
        raise ValueError("unpaired records")
    if workers:
        for h in HEROES:
            v = [a for a in ans if a["hero"] == h]
            print(
                split,
                k,
                h,
                len(v),
                [
                    sum(a[x] for a in v)
                    for x in ("first", "three", "reached", "passed", "won", "cap")
                ],
                flush=True,
            )
    return ans


if __name__ == "__main__":
    for k in sys.argv[3:] or PILOT:
        collect(sys.argv[1], k, int(sys.argv[2]))
