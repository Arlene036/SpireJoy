"""Post hoc follow-up. Swap the subsequent actor at every replicated winning draft."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import g135_late as late
import g137_bank as bank
import g138_play as play
from g26_eval import encode
from g55_bank import offset
from joyrm.settled30 import evaluate
from v8_collect import digest

STREAMS = range(138980000, 138980064)
KEYS = ("guard", "bridge", "joint", "mute", "louder")
OUT = Path("results/graph138-follow.json")


def selected(records):
    groups = defaultdict(list)
    for r in records["cases"]:
        if r["role"] == "draft" and r["selection"] == "terminal":
            groups[r["split"], r["hero"], r["opening"], r["tag"], r["index"]].append(r)
    return {k: g for k, g in groups.items() if any(d["wins"] for d in g)}


def run(task):
    job, i, k, a, streams = task
    part, h, s, tag, *_ = job
    g = bank.game(job)
    idx = offset(g, i, False)
    prefix = g["trace54"][:i]
    kind, _, n = g["trace54"][i]
    if kind != 10 or n < 2:
        raise ValueError("not a draft")
    if a is not None:
        prefix.append([kind, a, n])
    results = []
    with patch.object(late, "play", play):
        for stream in streams:
            r = late.run(k, h, s, stream, prefix)
            if any(r["bosses"][str(j)] != g["bosses"][str(j)] for j in range(idx)) or r[
                "trace54"
            ][i][::2] != [kind, n]:
                raise ValueError("history drift")
            y = bank.two_fights(r, idx, int(tag[1]), False)
            score = evaluate(r, full=True)["joy"]
            results.append(
                (
                    stream,
                    r["trace54"][i][1],
                    y[1],
                    y[-1],
                    score,
                    sha256(encode(r["trace54"][i:]).encode()).hexdigest(),
                )
            )
    return (part, h, s, tag, i, k, a), results


def main(workers):
    import torch

    import g137_confirm as cf
    import g138_diagnostics as diag

    torch.set_num_threads(1)
    inputs = json.loads(cf.OUT.read_text())
    if set(STREAMS) & set(inputs["streams"]):
        raise ValueError("reused confirmation stream")
    menus = selected(inputs)
    models = {k: diag.model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    probs = []
    tasks = []
    for part in sorted({key[0] for key in menus}):
        data, _ = diag.train.bosses.load(part, models["guard"][0])
        cases = [
            r
            for r in data
            if (part, r["hero"], r["opening"], r["tag"], r["index"]) in menus
        ]
        diag.predict(models, cases)
        records = {(r["hero"], r["opening"], r["index"]): r for r in cases}
        lookup = {x[:4]: x for x in bank.jobs(part)}
        for key, rows in menus.items():
            if key[0] != part:
                continue
            _, h, s, tag, i = key
            job = lookup[part, h, s, tag]
            t = records[h, s, i]
            if sorted(r["option"] for r in rows) != list(range(len(t["p"]))):
                raise ValueError("option missing")
            for r in rows:
                a = r["option"]
                if abs(t["dist"]["guard"][a] - r["prob"]["guard"]) > 1e-6:
                    raise ValueError("wrong actor")
                probs.append(
                    {
                        "menu": key,
                        "option": a,
                        "kind": r["kind"],
                        "entity": r["entity"],
                        "prob": {
                            x: float(t["dist"][x][a])
                            for x in (*KEYS, "joint0", "input_only")
                        },
                    }
                )
            for k in KEYS:
                for a in [None, *range(len(rows))]:
                    for j in range(0, len(STREAMS), 8):
                        tasks.append((job, i, k, a, list(STREAMS[j : j + 8])))
    data = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for n, (key, v) in enumerate(pool.map(run, tasks), 1):
            data[key].extend(v)
            if n % 40 == 0:
                print(n, len(tasks), flush=True)
    rec = []
    for key, v in data.items():
        if [r[0] for r in v] != list(STREAMS):
            raise ValueError("incomplete streams")
        rec.append(
            {
                "menu": key[:5],
                "actor": key[5],
                "action": key[6],
                "action_counts": {
                    str(a): c for a, c in Counter(r[1] for r in v).items()
                },
                "paths": len({r[5] for r in v}),
                "boss": sum(r[2] for r in v),
                "wins": sum(r[3] for r in v),
                "joy_wins": sum(r[3] and r[4] >= 0.7 for r in v),
                "scores": [r[4] for r in v if r[3]],
                "won_streams": [r[0] for r in v if r[3]],
            }
        )
    out = {
        "actors": {k: play.stamp(k) for k in KEYS},
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g138_follow.py",
                "g137_confirm.py",
                "g138_diagnostics.py",
                "g137_bank.py",
                "g138_play.py",
                "g135_late.py",
                "joyrm/settled30.py",
                cf.OUT,
            )
        },
        "streams": list(STREAMS),
        "probabilities": probs,
        "results": rec,
    }
    if OUT.exists() and json.loads(OUT.read_text()) != json.loads(encode(out)):
        raise ValueError("different outcomes")
    OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
