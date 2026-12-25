"""Directed observational labels, extracted only from matched simulator branches.

The selection of a pair uses the pre-action state. A run that did not win
has no complete two-boss observation and is masked for the combat tasks.
No card identity or graph tag defines a successful event.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g16_overlap import PACKAGE
from g17_collect import DATA, FOLDER, REPS, choose, verify
from g17_collect import TRAIN as FIRST
from g18_collect import OUT as SECOND
from g18_collect import TRAIN, digest, read, write
from g18_typed import NEEDS, vocabulary
from g20_hold import CHECK
from g20_run import HOLD, OUT, ROLES
from joyrm.lineage import transfers
from kg_run import GRAPH
from v9_data import decode
from v9_score import raw

TASKS = ("co_play", "out", "in", "out_paid", "in_paid", "paid", "repeat")
SOURCES = {
    "first": (DATA, FOLDER, FIRST),
    "second": (SECOND / "guide", SECOND / "guide", TRAIN),
    "test": (CHECK / "guide", CHECK / "guide", HOLD),
}


def events(boss):
    lo, n = boss["original"]
    ev = boss["events"]
    names = {
        i: a[2] for i, (_, _, _, a) in ev if a[0] == "play" and lo <= a[1] < lo + n
    }
    flow = raw(boss, k=max(t for _, (t, *_) in ev), detail=True)
    active = set()
    for j, i, amt in flow["ledger"]:
        if i not in names or amt <= 0:
            continue
        t, _, _, e = ev[j][1]
        if e[0] == "incoming" or (
            e[0] == "hit" and e[5][0] == "self" and t == ev[i][1][0]
        ):
            active.add(i)
    relay = set()
    paid = set()
    parents = transfers(boss, flow)[0]
    for i, edges in parents.items():
        if i not in names:
            continue
        for typ, p in edges:
            if typ == "play" and p in names and names[i] != names[p]:
                pair = names[p], names[i]
                relay.add(pair)
                if i in active:
                    paid.add(pair)
    return set(names.values()), relay, paid


def observed(a, b, logs):
    if len(logs) != 2:
        raise ValueError("incomplete encounters")
    seen, send, receive, out, inc, paid, repeat = 0, 0, 0, 0, 0, 0, 0
    for names, flow, hits in logs:
        if not hits <= flow or any(x not in names or y not in names for x, y in flow):
            raise ValueError("transfer without both plays")
        seen |= int(a in names and b in names)
        send |= int((a, b) in flow)
        receive |= int((b, a) in flow)
        out |= int((a, b) in hits)
        inc |= int((b, a) in hits)
        paid += int((a, b) in hits or (b, a) in hits)
    repeat = int(paid == 2)
    return [seen, send, receive, out, inc, int(paid > 0), repeat]


def record(which):
    src, prefix, seeds = SOURCES[which]
    meta = src.parent / "inputs.json" if which == "first" else src / "inputs.json"
    return {
        "events": digest(PACKAGE),
        "source": digest(Path(__file__)),
        "graph": digest(GRAPH),
        "needs": digest(NEEDS),
        "files": digest(meta),
        "tokens": digest(prefix / "records.json") if which == "first" else digest(meta),
        "seeds": seeds,
    }


def tokens(r, targets):
    # A grouped token may represent multiple copies. Average all upgrade variants.
    by = defaultdict(list)
    for j, (sec, cats) in enumerate(zip(r["sec"], r["cat"], strict=True)):
        name = targets.get(str(cats[17]))
        if sec == 29 and name:
            by[name].append(j)
    return by


def collect(which):
    src, prefix, seeds = SOURCES[which]
    spec = record(which)
    meta = json.loads(
        ((src.parent if which == "first" else src) / "inputs.json").read_text()
    )
    ref = (
        json.loads((prefix / "records.json").read_text()) if which == "first" else meta
    )
    targets = graph()["targets"]
    links, codes, roles = vocabulary(graph())
    rows = []
    stats = Counter()
    sums = np.zeros(len(TASKS), int)
    for h in ROLES:
        for s in seeds:
            k = f"{h}-{s}"
            path = src / (k + ".gz")
            bits = prefix / (k + ".bin")
            if digest(path) != meta[k][0] or digest(bits) != ref[k][1]:
                raise ValueError("changed training records")
            g, *branches = read(path)
            indices = choose(g, h, s)
            verify(g, branches, indices)
            roots = {r["index"]: r for r in decode(bits) if r["index"] in indices}
            if set(roots) != set(indices):
                raise ValueError("missing tokenization")
            stats.update(openings=1, roots=len(indices))
            for (act, _, options, choice, i), r in zip(
                g["picks"], g["kg"], strict=True
            ):
                if i not in roots:
                    continue
                if (
                    i != r[0]
                    or roots[i]["a"] != choice
                    or len(options) != roots[i]["n_classes"]
                    or roots[i]["dtype"] != 10
                ):
                    raise ValueError("choice correspondence")
                ids = tokens(roots[i], targets)
                observations = []
                for a, (kind, c) in enumerate(options):
                    stats["actions"] += 1
                    rollout = [
                        b
                        for b in branches
                        if b["fork"][0] == i
                        and b["fork"][2] in REPS
                        and b["fork"][3] == a
                    ]
                    if [b["fork"][2] for b in rollout] != list(REPS):
                        raise ValueError("missing action")
                    stats["branches"] += len(rollout)
                    candidate = targets.get(str(c)) if kind == 17 else None
                    if not candidate:
                        continue
                    existing = [
                        v
                        for v in sorted(set(r[1]))
                        if v != candidate
                        and ((candidate, v) in links or (v, candidate) in links)
                    ]
                    if not existing:
                        continue
                    logs = [
                        [events(f) for f in b["bosses"].values()]
                        for b in rollout
                        if b["won"]
                    ]
                    stats["eligible"] += 1
                    for v in existing:
                        stats["distinct_links"] += 1
                        if not ids[v]:
                            stats["missing_token"] += 1
                            continue
                        labels = [observed(candidate, v, t) for t in logs]
                        stats["censored"] += len(rollout) - len(labels)
                        stats["witnesses"] += len(labels)
                        for x in labels:
                            sums += x
                        observations.append(
                            [
                                a,
                                candidate,
                                v,
                                ids[v],
                                links.get((candidate, v), []),
                                links.get((v, candidate), []),
                                labels,
                            ]
                        )
                # Keep all menu alternatives for the independent action-value audit.
                rows.append([h, s, i, act, options, r[1], observations])
        print(which, h, stats, flush=True)
    header = {
        "spec": spec,
        "tasks": list(TASKS),
        "totals": stats,
        "positives": sums.tolist(),
        "roles": roles,
        "groups": len(codes),
    }
    path = OUT / (which + "-rows.json")
    write(path, rows)
    write(
        Path(f"results/graph20-labels-{which}.json"), {**header, "rows": digest(path)}
    )


def load(which):
    path = OUT / (which + "-rows.json")
    result = Path(f"results/graph20-labels-{which}.json")
    meta = json.loads(result.read_text())
    if meta["spec"] != record(which) or digest(path) != meta["rows"]:
        raise ValueError("label cache changed")
    return json.loads(path.read_text())


if __name__ == "__main__":
    for k in sys.argv[1:]:
        collect(k)
