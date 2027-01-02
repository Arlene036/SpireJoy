"""Matched forks measuring immediate and subsequent combat outcomes separately."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import g136_bank as old
import g137_open as natural
import g137_rescue as rescue
from g26_eval import encode
from g55_bank import offset
from g131_open import guard, read, save
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

BASE = natural.ROOT / "bank"
LIMIT = {"train": 64, "hold": 24}
ORDER = ("a3", "a2", "a1")


def path(job):
    part, h, s, tag, *_ = job
    return BASE / part / f"{tag}-{h}-{s}.z"


def mark(part):
    return BASE / part / "index.json"


def source(part):
    return {
        "rescue": rescue.source(part),
        "files": {
            str(p): digest(Path(p))
            for p in (
                rescue.mark(part),
                "g137_bank.py",
                "g136_bank.py",
                "g134_bank.py",
                "g55_bank.py",
                "g119_bank.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                "g56_policy.py",
                "v9_data.py",
            )
        },
    }


def jobs(part):
    observed = json.loads(rescue.mark(part).read_text())
    if observed["source"] != rescue.source(part):
        raise ValueError("unverified boundaries")
    queue = []
    for t, (job, sha, i) in zip(rescue.jobs(part), observed["entries"], strict=True):
        if list(t) != job:
            raise ValueError("different sources")
        if i is not None:
            queue.append((*t[:3], "a3", i, sha, t[3]))
    counts = Counter()
    census = json.loads(natural.mark(part).read_text())
    for t, (job, sha, bosses, cap) in zip(
        natural.jobs(part), census["entries"], strict=True
    ):
        if list(t) != job:
            raise ValueError("different opening")
        if cap:
            continue
        for tag, i in bosses:
            key = t[1], tag
            if tag in ("a1", "a2") and counts[key] < LIMIT[part]:
                queue.append((*t, tag, i, sha, sha))
                counts[key] += 1
    return sorted(queue, key=lambda j: (ORDER.index(j[3]), j[2], j[1]))


def game(job):
    part, h, s, tag, i, sha, origin = job
    p = rescue.path((part, h, s, origin)) if tag == "a3" else natural.path(job[:3])
    if digest(p) != sha or s not in natural.PARTS[part]:
        raise ValueError("wrong root")
    g = read(p)["game"]
    b = g["bosses"][str(i)]
    if "cap" in g or b["act"] != int(tag[1]) or b["room"] != "boss":
        raise ValueError("wrong target")
    return g


def two_fights(g, begin, act, combat):
    rows = g["bosses"]
    i = (
        begin
        if combat
        else next(
            (
                j
                for j in range(begin, len(rows))
                if rows[str(j)]["act"] == act and rows[str(j)]["room"] == "boss"
            ),
            None,
        )
    )
    b = old.boss_credit(g, i)
    second = [0, 0, 0.0]
    if i is not None and str(i + 1) in rows:
        r = rows[str(i + 1)]
        if not b[1] or (act == 3 and (r["act"] != 3 or r["room"] != "boss")):
            raise ValueError("invalid sequence")
        second = [1, int(r["cleared"]), scalar(credit(r, limit=window(r, True))[0])]
    if act == 3 and (int(g["won"]) != second[1] or (combat and not b[0])):
        raise ValueError("last pair is inconsistent")
    return b + second + [int(g["won"])]


def branch(cmd, env, g, idx, j, probe, tag):
    kind, _, n = g["trace54"][j]
    combat = kind == 1
    if kind not in (1, 10) or n < 2 or combat != (probe is not None):
        raise ValueError("wrong fork")
    begin = idx if combat else offset(g, j, False)
    menu, arms = old.sweep(cmd, env, g["trace54"][:j], kind, n, begin, g, probe)
    if menu["caps"] or len(arms) != n * 4 or menu["act"] != int(tag[1]):
        raise ValueError("bad menu")
    scores = [two_fights(x, begin, menu["act"], combat) for x in arms]
    for r, x in enumerate(arms):
        if x["fork"][2:] != [1 + r // n, r % n, n]:
            raise ValueError("unmatched option")
    return {
        "index": j,
        "tag": tag,
        "role": "combat" if combat else "draft",
        "row": menu["row"],
        "scores": [scores[i : i + n] for i in range(0, len(scores), n)],
    }


def collect(job):
    _part, h, s, tag, idx, *_ = job
    g = game(job)
    cmd, env = natural.start.settings("guard", h, s, False)
    env.update(SPIRE_STREAM=str(natural.STREAM), SPIRE_TRAIL54="1")
    turns = old.turns(g, idx)
    if tag != "a3" and turns:
        turns = [Random(137000 * idx + s).choice(turns)]
    result = [branch(cmd, env, g, idx, x[0], x, tag) for x in turns]
    i = old.draft(g, idx)
    if i is not None:
        result.append(branch(cmd, env, g, idx, i, None, tag))
    count = Counter(encounters=1)
    for m in result:
        count[tag + "/" + m["role"]] += 1
        count["options"] += len(m["scores"][0])
        wins = sum(y[-1] for x in m["scores"] for y in x)
        count["wins"] += wins
        count["positive_menus"] += int(wins > 0)
    return {"job": job, "menus": result, "counts": count}


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    x = read(p)
    if tuple(x["job"]) != job:
        raise ValueError("different root")
    return digest(p), x["counts"]


def main(part, n):
    src = source(part)
    guard(mark(part).parent, src)
    tasks = jobs(part)
    print(part, Counter((t[1], t[3]) for t in tasks))
    counts = defaultdict(Counter)
    hashes = []
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, stats) in zip(tasks, pool.map(one, tasks), strict=True):
            hashes.append(sha)
            counts[job[1]].update(stats)
            if len(hashes) % 16 == 0:
                print(
                    part, len(hashes), len(tasks), [c["wins"] for c in counts.values()]
                )
    doc = {"source": src, "counts": counts, "hashes": hashes}
    p = mark(part)
    if source(part) != src or (p.exists() and json.loads(p.read_text()) != doc):
        raise ValueError("collection drift")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(doc))
    tmp.replace(p)
    print(part, encode(counts))


if __name__ == "__main__":
    for part in sys.argv[2:]:
        main(part, int(sys.argv[1]))
