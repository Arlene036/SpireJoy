"""Pair a random subsequent play and the first legal use on every reward branch."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import g134_bank as prior
from g26_eval import encode
from g128_data import thaw
from g131_open import guard, read, save
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g135")
ROOT = BASE / "bank"
INDEX = ROOT / "index.json"
N = {"train": 384, "hold": 128}


def source():
    return {
        "actor": prior.source(),
        "files": {str(p): digest(Path(p)) for p in ("g135_bank.py", prior.INDEX)},
        "sizes": N,
    }


def jobs():
    return [
        job for job in prior.jobs() if job[2] - prior.PARTS[job[0]].start < N[job[0]]
    ]


def path(job):
    return ROOT / prior.path(job).name


def selections(rows, uid):
    """One menu on each side, matching the encounter and branch when possible."""
    pool = []
    first = None
    for r in rows:
        if r["dtype"] != 1 or r["n_classes"] < 2:
            continue
        pool.append(r["index"])
        if uid is not None and first is None and matched(r, uid):
            first = r["index"]
    return pool, first


def matched(row, uid):
    # Match identity, including other copies, without reading the sampled action.
    return [
        i
        for i, k in enumerate(row["cls_kind"])
        if k in (1, 2) and int(row["cat"][row["cls_tok"][i], 17]) == uid
    ]


def pair_indices(pool, first, battle, seed):
    if not pool:
        return None
    scope = pool if first is None else [i for i in pool if battle[i] == battle[first]]
    random = Random(seed).choice(scope)
    return (random, random if first is None else first)


def collect(job):
    _, h, s = job
    menu = read(prior.path(job))["menus"].get("draft")
    stats = Counter(openings=1)
    out = {"job": job, "stats": stats, "branches": []}
    if not menu:
        stats["no_draft"] = 1
        return out
    r = thaw(menu["row"])
    j, n = r["index"], r["n_classes"]
    c, e = prior.prev.settings("guard", h, s, False)
    e.update(SPIRE_STREAM="134000000", SPIRE_TRAIL54="1")
    g = json.loads(prior.execute(c, e).stdout)
    if prior.locate(g, s)["draft"] != j or g["trace54"][j][::2] != [10, n]:
        raise ValueError("wrong root")
    before = prior.offset(g, j, False)
    options = next(x[2] for x in g["picks"] if x[4] == j)
    if len(options) != n:
        raise ValueError("changed options")
    stats["draft"] = 1
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "rows"
        cmd = c.copy()
        cmd[5:7] = ["trace-cal", p]
        for a, (kind, uid) in enumerate(options):
            if r["cls_kind"][a] != kind or (
                kind == 17 and uid != r["cat"][r["cls_tok"][a], 17]
            ):
                raise ValueError("wrong branch identity")
            if kind != 17:
                uid = None
            cut = g["trace54"][:j] + [[10, a, n]]
            trial = json.loads(
                prior.execute(cmd, dict(e, SPIRE_PREFIX62=encode(cut))).stdout
            )
            if (
                trial["restart62"] != j + 1
                or trial["trace54"][: j + 1] != cut
                or trial["practice"]
                or trial["retry"]
                or "cap" in trial
                or any(
                    trial["bosses"][str(i)] != g["bosses"][str(i)]
                    for i in range(before)
                )
            ):
                raise ValueError("changed prefix")
            branch = {"option": a, "uid": uid, "menus": []}
            out["branches"].append(branch)
            stats["take" if uid is not None else "other"] += 1
            rows = {
                v["index"]: v for v in decode(p) if v["dtype"] == 1 and v["index"] > j
            }
            pool, first = selections(rows.values(), uid)
            probes = {q[0]: q for q in trial["probes51"]}
            indices = pair_indices(
                pool, first, {i: probes[i][1] for i in pool}, 1350000000 + 7 * s + a
            )
            if not indices:
                stats["no_play"] += 1
                continue
            branch["reachable"] = first is not None
            stats["reachable"] += int(first is not None)
            stats["paired"] += 1
            stats["different"] += int(indices[0] != indices[1])
            for tag, i in zip(("random", "first"), indices, strict=True):
                row = rows[i]
                indices_of_card = [] if uid is None else matched(row, uid)
                stats[tag + "_hits"] += int(bool(indices_of_card))
                idx = probes[i][1]
                stats[tag + "_act" + str(trial["bosses"][str(idx)]["act"])] += 1
                if branch["menus"] and i == indices[0]:
                    continue
                u = trial["trace54"][:i]
                x, _ = prior.sweep(c, e, u, 1, row["n_classes"], idx, trial, probes[i])
                if x["caps"]:
                    raise ValueError("capped action")
                replay = thaw(x["row"])
                if (
                    len(u) != i
                    or u[: j + 1] != cut
                    or (uid is not None and matched(replay, uid) != indices_of_card)
                ):
                    raise ValueError("changed menu")
                x["matching"] = indices_of_card
                x["battle"] = idx
                branch["menus"].append(x)
                stats["sweeps"] += 1
                stats["actions"] += row["n_classes"]
    return out


def one(args):
    job, sha = args
    file = path(job)
    if digest(prior.path(job)) != sha:
        raise ValueError("original drift")
    if not file.exists():
        save(file, collect(job))
    d = read(file)
    if tuple(d["job"]) != job:
        raise ValueError("wrong opening")
    return digest(file), d["stats"]


def main(n):
    start = source()
    guard(ROOT, start)
    src = json.loads(prior.INDEX.read_text())
    if src["source"] != prior.source():
        raise ValueError("source drift")
    old = dict(zip(prior.jobs(), src["hashes"], strict=True))
    counts = defaultdict(Counter)
    hashes = []
    cohort = jobs()
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, stats) in zip(
            cohort, pool.map(one, [(j, old[j]) for j in cohort]), strict=True
        ):
            counts["/".join(job[:2])].update(stats)
            hashes.append(sha)
            if len(hashes) % 16 == 0:
                print(len(hashes), len(cohort), flush=True)
    doc = {"source": start, "counts": counts, "hashes": hashes}
    if start != source() or (INDEX.exists() and json.loads(INDEX.read_text()) != doc):
        raise ValueError("drift")
    INDEX.write_text(encode(doc) + "\n")
    print(encode(counts))


if __name__ == "__main__":
    main(int(sys.argv[1]))
