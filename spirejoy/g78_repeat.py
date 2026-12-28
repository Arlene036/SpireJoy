"""Force every late draft option on fresh streams before comparing independent policies."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g26_eval import encode
from g53_screen import execute
from g78_play import BASE, KEYS, PRE, settings, stamp
from g78_schedule import PLAN
from v8_collect import digest

REPS = 16


def panel():
    roots = {}
    matches = {}
    for step, b in enumerate(json.loads(PLAN.read_text())[PRE:], PRE + 1):
        for h, s, kind, p, _ in b:
            if kind == "late":
                r = roots.setdefault((h, s, encode(p)), len(roots))
                matches[step, h] = r
    return list(roots), matches


def sweep(task):
    name, index, (hero, s, p), rep = task
    j = len(json.loads(p))
    cmd, env = settings(name, hero, s, False)
    env.update(
        SPIRE_PREFIX62=p,
        SPIRE_STREAM=str(8100000 + REPS * index + rep),
        SPIRE_FORK53="10",
        SPIRE_REPS53="1",
        SPIRE_TRAIL54="1",
    )
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "fork", str(j)]
        g, *out = map(json.loads, execute(cmd, env).stdout.splitlines())
    (menu,) = [m for m in g["picks"] if m[4] == j]
    act, floor, options, chosen, _ = menu
    n = len(options)
    if (
        encode(g["trace54"][:j]) != p
        or g["restart62"] != j
        or [a["fork"] for a in out] != [[j, act, 0, u, n] for u in range(n)]
        or any(x["retry"] or x["practice"] or "cap" in x for x in [g, *out])
        or any(g[t] != out[chosen][t] for t in ("won", "floor", "bosses", "deck"))
    ):
        raise ValueError("bad menu replication")
    return index, rep, floor, options, [int(a["won"]) for a in out]


def results(arms, observed):
    if len(arms) != REPS or any(r[2:4] != arms[0][2:4] for r in arms):
        raise ValueError("changed draft options")
    counts = [sum(col) for col in zip(*(x[4] for x in arms), strict=True)]
    if len(counts) != len(arms[0][3]):
        raise ValueError("incomplete sweep")
    prior = [0] * len(counts)
    for r in observed:
        if r["options"] != len(counts) or len(r["values"]) != 2 * len(counts):
            raise ValueError("unmatched observations")
        for i, y in enumerate(r["values"]):
            prior[i % len(prior)] += int(y[0])
    return {"training_reps": len(observed) * 2, "training": prior, "fresh": counts}


def main(workers):
    roots, matches = panel()
    vocab = load_vocab()
    output = {
        "plan": digest(PLAN),
        "code": digest(Path(__file__)),
        "policies": {k: stamp(k) for k in KEYS},
        "reps": REPS,
        "menus": {},
    }
    for k in KEYS:
        training = defaultdict(list)
        for b in map(
            json.loads, (BASE / k / "train.jsonl").read_text().splitlines()[PRE:]
        ):
            for r in b["outcomes"]:
                if r["phase"] == "late":
                    i = matches[b["step"], r["hero"]]
                    h, s, p = roots[i]
                    if r["opening"] != s or r["at"] != len(json.loads(p)):
                        raise ValueError("wrong restart point")
                    training[i].append(r)
        tasks = [(k, i, r, u) for i, r in enumerate(roots) for u in range(REPS)]
        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(sweep, tasks))
        for i, (h, _, _) in enumerate(roots):
            group = rows[i * REPS : (i + 1) * REPS]
            options = group[0][3]
            if any(t not in (17, 18) for t, _ in options):
                raise ValueError("unknown action")
            meta = {
                "hero": h,
                "floor": group[0][2],
                "options": [
                    vocab[v][1].removesuffix("_CARD") if t == 17 else "SKIP"
                    for t, v in options
                ],
            }
            row = output["menus"].setdefault(str(i), {**meta, "arms": {}})
            if any(row[t] != v for t, v in meta.items()):
                raise ValueError("different menu across arms")
            row["arms"][k] = results(group, training[i])
        print(k, len(rows), flush=True)
    Path("results/graph78-repeat.json").write_text(encode(output) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
