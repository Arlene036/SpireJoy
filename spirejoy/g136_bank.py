"""All-action boss and preceding draft sweeps, plus one reached last boss per opening."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

import g134_bank as fork
import g136_open as natural
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from g131_open import guard, read, save
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

ROOT = natural.ROOT / "bank"
LIMIT = {"train": {"a1": 96, "a2": 128}, "hold": {"a1": 32, "a2": 48}}
ORDER = ("final", "a3", "a2", "a1")


def path(job):
    part, h, s, tag, *_ = job
    return ROOT / part / f"{tag}-{h}-{s}.z"


def mark(part):
    return ROOT / part / "index.json"


def source(part):
    return {
        "open": natural.source(),
        "files": {
            str(p): digest(Path(p))
            for p in (
                natural.mark(part),
                "g136_bank.py",
                "GRAPH136_PLAN.md",
                "g134_bank.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                "g128_data.py",
                "g119_bank.py",
                "g56_policy.py",
            )
        },
    }


def jobs(part):
    index = json.loads(natural.mark(part).read_text())
    if index["source"] != natural.source():
        raise ValueError("opening drift")
    counts = Counter()
    selected = []
    for job, (seen, sha, bosses, cap) in zip(
        natural.jobs(part), index["entries"], strict=True
    ):
        if job != tuple(seen):
            raise ValueError("changed cohort")
        if cap:
            continue
        for tag, idx in bosses:
            key = job[1], tag
            if tag in LIMIT[part] and counts[key] >= LIMIT[part][tag]:
                continue
            counts[key] += 1
            selected.append((*job, tag, idx, sha))
    return sorted(selected, key=lambda t: (ORDER.index(t[3]), t[2], t[1]))


def turns(g, idx):
    menus = {}
    for obs in g["probes51"]:
        i, b, turn, kind = obs[:4]
        if b == idx and kind == 1 and g["trace54"][i][2] > 1:
            menus.setdefault(turn, obs)
    return list(menus.values())


def draft(g, idx):
    act = g["bosses"][str(idx)]["act"]
    options = [
        p[4]
        for p in g["picks"]
        if p[0] == act and len(p[2]) > 1 and offset(g, p[4], False) <= idx
    ]
    return max(options, default=None)


def boss_credit(x, idx):
    b = x["bosses"].get(str(idx))
    if b is None or b["room"] != "boss":
        return [0, 0, 0]
    return [1, int(b["cleared"]), scalar(credit(b, limit=window(b, True))[0])]


def sweep(c, e, cut, kind, n, idx, g, original):
    j = len(cut)
    env = dict(
        e,
        SPIRE_FORK53=str(kind),
        SPIRE_REPS53=str(fork.REPS + 1),
        SPIRE_PREFIX62=encode(cut),
    )
    cmd = c.copy()
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "moves"
        cmd[5:7] = ["sweep", p, str(j)]
        base, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        row = next(v for v in fork.decode(p) if v["index"] == j)
    a = row["a"]
    act = arms[0]["fork"][1]
    if (
        base["trace54"][:j] != cut
        or base["restart62"] != j
        or base["trace54"][j] != [kind, a, n]
        or row["dtype"] != kind
        or not row["sample"]
        or row["n_classes"] != n
        or [x["fork"] for x in arms]
        != [[j, act, r, i, n] for r in range(fork.REPS + 1) for i in range(n)]
        or any(arms[a][k] != base[k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["practice"] or x["retry"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(t)] != g["bosses"][str(t)] for t in range(idx) for x in arms
        )
    ):
        raise ValueError("bad fork or prefix")
    if kind == 10:
        if next(t[:3] for t in base["picks"] if t[4] == j) != next(
            t[:3] for t in g["picks"] if t[4] == j
        ):
            raise ValueError("draft changed")
        row["edge"], _ = fork.context(base, row)
    else:
        probe = next(x for x in base["probes51"] if x[0] == j)
        if (
            probe[:5] != [j, idx, original[2], kind, act]
            or probe[5:] != original[5:]
            or not row["is_combat"]
        ):
            raise ValueError("changed search or combat")
        row["edge"] = np.zeros((n, 10), np.float32)
        row["edge"][:, 0] = fork.adjust(probe[5])
    # Never expand secondary menus here. A kill can lead straight to a
    # selection at the next boss. Its action is not a child of this turn.
    caps = sum("cap" in x for x in arms)
    vs = [fork.outcome(x, idx, act) for x in arms[n:]] if not caps else []
    return {
        "act": act,
        "row": fork.freeze(row),
        "caps": caps,
        "values": [vs[i : i + n] for i in range(0, len(vs), n)],
    }, arms[n:]


def evaluate(c, e, g, idx, j, probe, tag, collector):
    """Compute boss-specific credit on the same four continuations."""
    kind, _, n = g["trace54"][j]
    cut = g["trace54"][:j]
    begin = idx if kind == 1 else offset(g, j, False)
    menu, arms = sweep(c, e, cut, kind, n, begin, g, probe)
    if menu["caps"] or len(arms) != n * fork.REPS:
        raise ValueError("incomplete fork")
    extra = []
    for r, x in enumerate(arms):
        if x["fork"][2:] != [1 + r // n, r % n, n]:
            raise ValueError("action order")
        # Draft and play can have different numbers of intervening fights.
        target = (
            idx
            if kind == 1
            else next(
                (
                    b
                    for b in range(begin, len(x["bosses"]))
                    if x["bosses"][str(b)]["act"] == menu["act"]
                    and x["bosses"][str(b)]["room"] == "boss"
                ),
                None,
            )
        )
        extra.append(boss_credit(x, target))
        if kind == 1 and tag == "a3" and x["bosses"][str(idx)]["cleared"]:
            later = [
                i
                for i in range(idx + 1, len(x["bosses"]))
                if x["bosses"][str(i)]["room"] == "boss"
            ]
            if later:
                after = next((z[0] for z in x["probes51"] if z[1] == later[0]), None)
                if after is not None:
                    trace = cut + [[kind, r % n, n]] + x["trace54"]
                    if len(trace) != x["end"] or after <= j:
                        raise ValueError("invalid trace")
                    pre = trace[:after]
                    collector.setdefault(
                        encode(pre), (pre, later[0], x["bosses"][str(idx)])
                    )
    menu.update(
        tag=tag,
        role="draft" if kind == 10 else "combat",
        boss=[extra[i : i + n] for i in range(0, len(extra), n)],
    )
    return menu


def collect(job):
    part, h, s, tag, idx, sha = job
    p = natural.path(job[:3])
    if digest(p) != sha or s not in natural.PARTS[part]:
        raise ValueError("stale start")
    g = read(p)["game"]
    if g["bosses"][str(idx)]["room"] != "boss" or "cap" in g:
        raise ValueError("not eligible")
    c, e = natural.start.settings("guard", h, s, False)
    e.update(SPIRE_STREAM=str(natural.STREAM), SPIRE_TRAIL54="1")
    rng = Random(s + 136000 * idx)
    collector = {}
    result = []
    stats = Counter(openings=1)
    opts = turns(g, idx)
    if tag in LIMIT[part] and opts:
        opts = [rng.choice(opts)]
    for obs in opts:
        result.append(evaluate(c, e, g, idx, obs[0], obs, tag, collector))
    if tag != "final":
        j = draft(g, idx)
        if j is not None:
            result.append(evaluate(c, e, g, idx, j, None, tag, collector))
    stats["prefixes"] = len(collector)
    if collector and not any(
        g["bosses"][str(i)]["room"] == "boss" for i in range(idx + 1, len(g["bosses"]))
    ):
        pre, last, before = rng.choice(list(collector.values()))
        trial = json.loads(execute(c, dict(e, SPIRE_PREFIX62=encode(pre))).stdout)
        if (
            trial["restart62"] != len(pre)
            or trial["trace54"][: len(pre)] != pre
            or trial["practice"]
            or trial["retry"]
            or "cap" in trial
            or trial["bosses"][str(idx)] != before
            or trial["bosses"][str(last)]["room"] != "boss"
        ):
            raise ValueError("invalid final boss start")
        stats["reached_final"] = 1
        for obs in turns(trial, last):
            result.append(evaluate(c, e, trial, last, obs[0], obs, "final", {}))
    for row in result:
        stats[row["tag"] + "/" + row["role"]] += 1
        stats["actions"] += len(row["values"][0])
        stats["wins"] += sum(y[6] for batch in row["values"] for y in batch)
    return {"job": job, "menus": result, "stats": stats}


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    x = read(p)
    if tuple(x["job"]) != job:
        raise ValueError("incorrect root")
    return digest(p), x["stats"]


def main(part, n):
    signature = source(part)
    guard(mark(part).parent, signature)
    tasks = jobs(part)
    print(part, Counter(j[3] for j in tasks), flush=True)
    counts = defaultdict(Counter)
    hashes = []
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, stats) in zip(tasks, pool.map(one, tasks), strict=True):
            counts[job[1]].update(stats)
            hashes.append(sha)
            if len(hashes) % 16 == 0:
                print(
                    part,
                    len(hashes),
                    len(tasks),
                    [c["wins"] for c in counts.values()],
                    flush=True,
                )
    doc = {"source": signature, "counts": counts, "hashes": hashes}
    p = mark(part)
    if source(part) != signature or (p.exists() and json.loads(p.read_text()) != doc):
        raise ValueError("changed inputs")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(doc))
    tmp.replace(p)
    print(part, encode(counts), flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        main(part, int(sys.argv[1]))
