"""Match two continuations on every legal action at the same Act 2 state."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g131_open as src
from g26_eval import encode
from g53_screen import execute
from g112_bank import start_key
from g128_data import thaw
from joyrm.post127 import evaluate
from v8_collect import digest

REPS = 4
POLICIES = ("parent", "dense")


def source(part):
    headers = json.loads(src.mark(part).read_text())
    if headers["source"] != src.source():
        raise ValueError("bank drift")
    return {
        "policies": {k: src.old.stamp(k) for k in POLICIES},
        "bank": digest(src.mark(part)),
        "code": {
            f: digest(Path(f))
            for f in ("g131_fork.py", "joyrm/post127.py", "joyrm/settled30.py")
        },
    }


def jobs(part):
    meta = json.loads(src.mark(part).read_text())
    for job, sha in zip(src.jobs(part), meta["hashes"], strict=True):
        p = src.entry(job)
        if digest(p) != sha:
            raise ValueError("prefix changed")
        for tag in src.read(p)["menus"]:
            yield (*job, tag)


def path(job):
    part, h, s, tag = job
    return src.BASE / "fork" / part / f"{h}-{s}-{tag}.z"


def mark(part):
    return src.BASE / "fork" / part / "index.json"


def simulate(job, v, actor):
    _, h, s, tag = job
    j = len(v["cut"])
    idx = v["idx"]
    n = v["row"]["n_classes"]
    kind = v["row"]["dtype"]
    cmd, e = src.old.settings(actor, h, s, False)
    e.update(
        SPIRE_PREFIX62=encode(v["cut"]),
        SPIRE_REPS53=str(REPS),
        SPIRE_FORK53=str(kind),
        SPIRE_STREAM="131020000",
        SPIRE_TRAIL54="1",
    )
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "trace", str(j)]
        base, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
    a = base["trace54"][j][1]
    if (
        base["trace54"][:j] != v["cut"]
        or base["restart62"] != j
        or base["trace54"][j] != [kind, a, n]
        or [r["fork"] for r in arms]
        != [[j, 2, i, k, n] for i in range(REPS) for k in range(n)]
        or any(base[k] != arms[a][k] for k in ("won", "deck", "floor", "bosses"))
    ):
        raise ValueError(("intervention drift", job, actor))
    if tag == "draft":
        if next(x[:3] for x in base["picks"] if x[4] == j) != v["options"]:
            raise ValueError("draft options")
    elif start_key(base["bosses"][str(idx)]) != v["key"]:
        raise ValueError("fight mismatch")
    ys = []
    caps = 0
    for r in arms:
        if (
            r["restart62"]
            or r["retry"]
            or r["practice"]
            or any(r["bosses"][str(i)] != base["bosses"][str(i)] for i in range(idx))
        ):
            raise ValueError("prior change")
        caps += int("cap" in r)
        ys.append(evaluate(r["bosses"], idx, r["won"], 2))
    return np.array(ys).reshape(REPS, n, 8).tolist(), caps


def one(job):
    p = path(job)
    if not p.exists():
        v = src.read(src.entry(job[:3]))["menus"][job[-1]]
        rows, caps = zip(*(simulate(job, v, k) for k in POLICIES), strict=True)
        src.save(p, {"job": job, "rows": rows, "caps": sum(caps)})
    d = src.read(p)
    if tuple(d["job"]) != job:
        raise ValueError("wrong menu")
    raw = np.asarray(d["rows"])
    if (
        raw.shape[:2] != (2, REPS)
        or raw.shape[3] != 8
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 1.000001
    ):
        raise ValueError("invalid outputs")
    return digest(p), Counter(
        menus=1,
        options=raw.shape[2],
        runs=raw.size // 8,
        censored=int(d["caps"] > 0),
        caps=d["caps"],
        wins=int(raw[..., 6].sum()),
        advanced=int(raw[..., 7].sum()),
    )


def records(part):
    idx = json.loads(mark(part).read_text())
    if idx["source"] != source(part):
        raise ValueError("input mismatch")
    for job, code in zip(jobs(part), idx["hashes"], strict=True):
        if digest(path(job)) != code:
            raise ValueError("modified menu")
        d = src.read(path(job))
        if d["caps"]:
            continue
        v = src.read(src.entry(job[:3]))["menus"][job[-1]]
        y = np.array(d["rows"])
        yield thaw(v["row"]) | {
            "hero": job[1],
            "tag": job[-1],
            "opening": job[2],
            "act": 2,
            "room": v.get("room"),
            "prob": np.array(v["prob"]),
            "values": y,
            "fight": v.get("fight"),
            "turn": v.get("turn"),
        }


def main(part, n):
    start = source(part)
    src.guard(mark(part).parent, start)
    todo = list(jobs(part))
    hashes = []
    stats = defaultdict(Counter)
    with ProcessPoolExecutor(n) as pool:
        for job, (code, c) in zip(todo, pool.map(one, todo), strict=True):
            hashes.append(code)
            stats[job[1] + "/" + job[-1]].update(c)
            if len(hashes) % 48 == 0:
                print(
                    part,
                    len(hashes),
                    len(todo),
                    sum(x["runs"] for x in stats.values()),
                    flush=True,
                )
    if start != source(part):
        raise ValueError("drift")
    mark(part).write_text(encode({"source": start, "hashes": hashes, "groups": stats}))
    print(part, dict(stats), flush=True)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        main(p, int(sys.argv[1]))
