"""Post-hoc confirmation at the only winning holdout fork. No fitting or selection."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g140_bank as bank
import g146_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g146_flow import measure
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

SOURCE = Path("results/graph146-suffix.json")
FRESH = range(146800000, 146800064)


def trial(job):
    key, h, s, trace, idx, action, n, stream = job
    c, e = play.settings(key, h, s, False)
    prefix = trace + [[10, action, n]]
    e.update(
        SPIRE_STREAM=str(stream),
        SPIRE_SAMPLE122=str(stream * 1000000007 + s),
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(prefix),
    )
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(prefix)] != prefix
        or g["restart62"] != len(prefix)
        or g["practice"]
        or g["retry"]
    ):
        raise ValueError("bad fork")
    rows = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    if len(rows) < idx:
        raise ValueError("missing fights")
    scores = [scalar(credit(b, limit=window(b, True))[0]) for b in rows]
    rec = {
        "stream": stream,
        "action": action,
        "key": key,
        "cap": int("cap" in g),
        "won": int(g["won"]),
        "past": scores[:idx],
        "future": scores[idx:],
        "past_id": [b["boss"] for b in rows[:idx]],
        "boss": sum(b["room"] == "boss" for b in rows[idx:]),
    }
    if rec["won"]:
        rec["final_size"] = len(g["deck"])
        rec["fights"] = [
            {
                "name": b["boss"],
                "room": b["room"],
                "turns": b["turns"],
                "flow": measure(b),
            }
            for b in rows[idx:]
        ]
    return rec


def main(workers):
    x = json.loads(SOURCE.read_text())
    selected = [
        r for r in x["rows"] if any(t[4] for k in ("parent", "joint") for t in r[k])
    ]
    if (
        len(selected) != 1
        or selected[0]["kind"] != 10
        or set(x["streams"]) & set(FRESH)
    ):
        raise ValueError("scope changed")
    r = selected[0]
    h, s, _act, j = r["key"]
    path = bank.census.path(("hold", h, s))
    g = bank.read(path)["game"]
    idx = bank.offset(g, j, False)
    _, floor, opts, _, _ = next(t for t in g["picks"] if t[4] == j)
    ids = vocab()
    options = [name(ids[token][1]) if kind == 17 else "skip" for kind, token in opts]
    past = [g["bosses"][str(i)] for i in range(idx)]
    scores = [scalar(credit(b, limit=window(b, True))[0]) for b in past]
    identity = [b["boss"] for b in past]
    jobs = [
        (k, h, s, g["trace54"][:j], idx, a, len(opts), stream)
        for stream in [*x["streams"], *FRESH]
        for k in ("parent", "joint")
        for a in range(len(opts))
    ]
    summary = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, out in enumerate(pool.map(trial, jobs, chunksize=2)):
            if out.pop("past") != scores or out.pop("past_id") != identity:
                raise ValueError("mismatched past")
            k = out.pop("key")
            a = out.pop("action")
            if not out["future"]:
                raise ValueError("no future")
            c = summary.setdefault(
                k + "/" + str(a), {"fresh": Counter(), "examples": [], "old": 0}
            )
            if out["stream"] in FRESH:
                c["fresh"].update(
                    n=1, win=out["won"], cap=out["cap"], boss=int(out["boss"] > 0)
                )
            else:
                c["old"] += out["won"]
            if out["won"]:
                c["examples"].append(out)
            if i % 80 == 0:
                print(i, flush=True)
    for a in range(len(opts)):
        for k in ("parent", "joint"):
            row = summary[k + "/" + str(a)]
            if (
                row["fresh"]["n"] != len(FRESH)
                or row["old"] != len(x["streams"]) * r[k][a][4]
            ):
                raise ValueError("incorrect suffix reproduction")
    result = {
        "key": r["key"],
        "past": scores,
        "options": options,
        "floor": floor,
        "original": x["streams"],
        "fresh": list(FRESH),
        "sums": summary,
        "old_top": r["old"],
        "new_top": r["new"],
        "actors": x["actors"],
        "source": {
            str(p): digest(Path(p))
            for p in (
                SOURCE,
                path,
                "g146_tail.py",
                "g146_flow.py",
                "g146_play.py",
                "g140_bank.py",
                "joyrm/settled30.py",
            )
        },
    }
    Path("results/graph146-tail.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
