"""Counterfactual boss and elite controls. Compare policies on identical first decisions."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g30_rollout import collect
from g35_challenge import paired
from g35_probe import BIN, REPEATS, replay
from g39_design import ARMS, OUT, PRE
from g39_eval import POLICIES, STREAM, read
from joyrm.hard35 import damage
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


def schedule():
    # First boss of every reached game. First elite of up to 48 openings per block,
    # plus those on the way to an included boss. Never select on practice outcomes.
    out = []
    for h, rows in read("pre").items():
        for block in [rows[:500], rows[500:]]:
            starts = {r["opening"] for r in block if r["met_boss"]}
            starts.update([r["opening"] for r in block if r["met_elite"]][:48])
            out.extend((h, s, 1) for s in sorted(starts))
    return out


def sample(item):
    key, (h, s, act) = item
    g = replay(h, s, POLICIES[key], actor=PRE)
    branches = g.pop("practice")
    natural = collect(PRE, h, s, STREAM)[1]
    if g != natural or "cap" in g:
        raise ValueError("main run changed")
    target = {}
    for k, trial in sorted(branches.items(), key=lambda kv: int(kv[0])):
        b = g["bosses"][k]
        if b["act"] != act or b["room"] in target:
            continue
        rows = []
        for _, _, result, events, view in trial[1:]:
            v = {"events": events, "observed": view, "boss": b["boss"]}
            full = scalar(credit(v, limit=window(v, True))[0])
            rows.append(
                [
                    int(result),
                    damage(v),
                    max(e[0] for _, e in events),
                    full,
                    full - scalar(credit(v)[0]),
                ]
            )
        if len(rows) != REPEATS:
            raise ValueError("stream count changed")
        target[b["room"]] = {"room_id": k, "enemy": b["boss"], "observations": rows}
    return [h, s, act, target]


def run(key, n):
    p = OUT / f"challenge-{key}.json"
    if p.exists():
        raise FileExistsError(p)
    check = identity(POLICIES[key])
    with ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(sample, [(key, item) for item in schedule()]))
    if check != identity(POLICIES[key]):
        raise ValueError("changed policy")
    data = {
        "actor": check,
        "parent": identity(PRE),
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
        "rows": rows,
    }
    p.write_text(encode(data))
    print(key, len(rows), sum(len(v[-1]) for v in rows), flush=True)


def grouped(key):
    d = json.loads((OUT / f"challenge-{key}.json").read_text())
    rows = d.pop("rows")
    if d != {
        "actor": identity(POLICIES[key]),
        "parent": identity(PRE),
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
    }:
        raise ValueError("different run")
    outputs = defaultdict(dict)
    if [tuple(r[:3]) for r in rows] != schedule():
        raise ValueError("missing opening")
    for h, s, act, v in rows:
        for kind, obj in v.items():
            outputs[(h, str(act) + "_" + kind)][s, obj["room_id"], obj["enemy"]] = obj[
                "observations"
            ]
    return outputs


def report():
    base = grouped("pre")
    guard = grouped("guard")
    course = grouped("course")
    boss = grouped("boss")
    data = {"streams": REPEATS, "by_arm": {}, "binary": digest(BIN)}
    for k in ARMS:
        r = base if identity(POLICIES[k]) == identity(PRE) else grouped(k)
        if set(r) != set(base):
            raise ValueError("lost a condition")
        data["by_arm"][k] = {
            h: {t: paired(r[h, t], base[h, t]) for hero, t in base if hero == h}
            for h in HEROES
        }
        for h, groups in data["by_arm"][k].items():
            for t, row in groups.items():
                row["vs_course"] = paired(r[h, t], course[h, t])["vs_parent"]
                row["vs_boss"] = paired(r[h, t], boss[h, t])["vs_parent"]
                row["vs_guard"] = paired(r[h, t], guard[h, t])["vs_parent"]
    Path("results/graph39-challenge.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1], int(sys.argv[2]))
