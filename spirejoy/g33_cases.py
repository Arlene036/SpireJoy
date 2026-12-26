"""For all observed Act 2 clears, contrast conditional and full-opening repeats."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g32_probe import episode
from g33_design import ARMS, OUT, PRE
from g33_eval import POLICIES, read, verify

REPEATS = range(81, 93)


def summarize(fight, trials):
    def plays(events):
        return Counter(e[2] for _, (_, _, _, e) in events if e[0] == "play")

    usage = plays(fight["events"])
    common = usage.most_common(5)
    most = common[0][0] if common else None
    return {
        "act": fight["act"],
        "turns": fight["turns"],
        "encounter": fight["boss"],
        "greedy": int(trials[1][2]),
        "extra": len(trials) - 2,
        "repeated": sum(int(t[2]) for t in trials[2:]),
        "common": common,
        "top_repetitions": [plays(t[3])[most] for t in trials[2:]],
    }


def one(path, hero, start):
    g = episode(path, hero, start)
    group = g.pop("practice")
    actual = collect(path, hero, start, STREAM)[1]
    if g != actual:
        raise ValueError("replay changed observed trajectory")
    fights = [
        summarize(b, group[k])
        for k, b in g["bosses"].items()
        if b["room"] == "boss" and b["act"] <= 2 and b["cleared"]
    ]
    if sorted(f["act"] for f in fights) != [1, 2]:
        raise ValueError("unverified boss outcome")
    return {
        "ending_size": len(g["deck"]),
        "floor": g["floor"],
        "bosses": sorted(fights, key=lambda x: x["act"]),
    }


def rerun(job):
    path, h, s, stream = job
    return collect(path, h, s, stream)[0]


def inspect(k, workers):
    actor = POLICIES[k]
    same = identity(actor) == identity(PRE)
    rows = read("pre" if same else k)
    report = {"model": verify(k)}
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            selected = [x for x in rows[h] if x["act2"]]
            cases = []
            for x in selected:
                s = x["opening"]
                rec = one(actor, h, s)
                runs = list(pool.map(rerun, [(actor, h, s, n) for n in REPEATS]))
                rec.update(
                    retries=len(runs),
                    act1=sum(r["acts"] >= 1 for r in runs),
                    act2=sum(r["acts"] >= 2 for r in runs),
                    won=sum(r["won"] for r in runs),
                )
                if rec["floor"] != x["floor"] or rec["ending_size"] != x["size"]:
                    raise ValueError("wrong game")
                cases.append(rec)
            report[h] = cases
    return report


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        path = OUT / "cases-pre.json"
        data = inspect("pre", 2)
    else:
        path = Path("results/graph33-cases.json")
        data = {}
        baseline = OUT / "cases-pre.json"
        for k in ARMS:
            if baseline.exists() and verify(k) == identity(PRE):
                rec = json.loads(baseline.read_text())
                if rec["model"] != verify(k):
                    raise ValueError("unmatched parent")
                data[k] = rec
            else:
                data[k] = inspect(k, int(sys.argv[1]))
        print([(k, [len(data[k][h]) for h in HEROES]) for k in data])
    path.write_text(encode(data) + "\n")
