"""Complete play, combat-choice and card-reward menus, sampled by act."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import g136_bank as fork
import g136_open as census
import g139_play as prev
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g131_open import guard, read, save
from v8_collect import digest

ROOT = Path("runs/g140")
PARTS = {"train": range(337100000, 337100256), "hold": range(337200000, 337200096)}
TEST = [b + i for b in (338100000, 338300000, 338500000, 338700000) for i in range(250)]
STREAM = 140010000


def mark(part):
    return ROOT / "bank" / part / "index.json"


def path(job):
    part, h, s, act, _ = job
    return mark(part).parent / f"{act}-{h}-{s}.z"


def source(part):
    seq = [*PARTS["train"], *PARTS["hold"], *TEST]
    if min(seq) <= max(prev.TEST) or len(seq) != len(set(seq)):
        raise ValueError("overlap")
    return {
        "actor": prev.stamp("guard"),
        "files": {
            str(p): digest(Path(p))
            for p in (
                "GRAPH140_PLAN.md",
                "g140_bank.py",
                "g136_open.py",
                "g136_bank.py",
                "g134_bank.py",
                "g55_bank.py",
                "g131_open.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                census.mark(part),
                prev.BIN,
            )
        },
    }


def jobs(part):
    archive = json.loads(census.mark(part).read_text())
    if archive["source"] != census.source():
        raise ValueError("different census")
    limit = {"train": 224, "hold": 64}[part]
    counts = Counter()
    tasks = []
    for (p, h, s), sha, bosses, cap in archive["entries"]:
        if p != part or s not in census.PARTS[p]:
            raise ValueError("wrong split")
        if not bosses or cap:
            continue
        if counts[h] >= limit and len(bosses) < 2:
            continue
        # Include Act 3 even when the actor lost its first encounter there.
        game = read(census.path((part, h, s)))["game"]
        entered = {b["act"] for b in game["bosses"].values()}
        if 2 in entered and counts[h] < limit:
            tasks.append((part, h, s, 2, sha))
            counts[h] += 1
        if 3 in entered:
            tasks.append((part, h, s, 3, sha))
    return sorted(tasks, key=lambda x: -x[3]) + [
        (part, h, s, 1, "") for s in PARTS[part] for h in HEROES
    ]


def select(g, s, act):
    by_type = defaultdict(list)
    for j, _, _, kind, a, *_ in g["probes51"]:
        if a == act and kind in (1, 2):
            by_type[kind].append(j)
    for a, _, opts, _, j in g["picks"]:
        if a == act and len(opts) > 1:
            by_type[10].append(j)
    for k in (2, 1, 10):
        if by_type[k]:
            yield Random(s * 100 + 10 * act + k).choice(by_type[k])


def collect(job):
    part, h, s, act, sha = job
    c, e = prev.settings("guard", h, s, False)
    e.update(SPIRE_STREAM=str(census.STREAM if sha else STREAM), SPIRE_TRAIL54="1")
    if sha:
        p = census.path((part, h, s))
        if digest(p) != sha:
            raise ValueError("changed episode")
        g = read(p)["game"]
    else:
        g = json.loads(execute(c, e).stdout)
    trace = g["trace54"]
    if g["restart62"] or g["practice"] or g["retry"] or g["end"] != len(trace):
        raise ValueError("wrong episode")
    stats = Counter(entries=1)
    menus = []
    for j in select(g, s, act):
        kind, _, n = trace[j]
        idx = offset(g, j, kind != 10)
        probe = next((p for p in g["probes51"] if p[0] == j), None)
        try:
            menu, arms = fork.sweep(c, e, trace[:j], kind, n, idx, g, probe)
        except KeyError as exc:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if not (
                tb.tb_frame.f_code.co_filename.endswith("joyrm/post127.py")
                and str(exc.args[0]).isdigit()
            ):
                raise
            stats["incomplete"] += 1
            continue
        if menu["caps"]:
            stats["cap"] += 1
            continue
        if menu["act"] != act or len(arms) != 4 * n:
            raise ValueError("missing arm")
        role = {1: "play", 2: "prompt", 10: "draft"}[kind]
        menus.append(dict(menu, role=role, index=j))
        stats.update([role])
        stats["actions"] += n
        stats["wins"] += sum(x["won"] for x in arms)
    return {"job": job, "menus": menus, "stats": stats}


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    data = read(p)
    if tuple(data["job"]) != job:
        raise ValueError("bad key")
    return digest(p), data["stats"]


def run(part, workers):
    src = source(part)
    tasks = jobs(part)
    guard(mark(part).parent, src)
    counter = defaultdict(Counter)
    hashes = []
    with ProcessPoolExecutor(workers) as pool:
        for job, (sha, stats) in zip(tasks, pool.map(one, tasks), strict=True):
            counter[f"{job[1]}/{job[3]}"].update(stats)
            hashes.append(sha)
            if len(hashes) % 32 == 0:
                print(part, len(hashes), len(tasks), flush=True)
    doc = {"source": src, "hashes": hashes, "counts": counter}
    p = mark(part)
    if source(part) != src or (p.exists() and json.loads(p.read_text()) != doc):
        raise ValueError("changed partition")
    p.with_suffix(".tmp").write_text(encode(doc))
    p.with_suffix(".tmp").replace(p)
    print(part, encode(counter), flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        run(part, int(sys.argv[1]))
