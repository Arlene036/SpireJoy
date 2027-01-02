"""Check winning forks and tied controls against all its alternatives on fresh streams."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g135_late as late
import g137_bank as bank
import g137_diagnostics as diag
import g137_play as play
from g26_eval import encode
from g29_usage import name, vocab
from g55_bank import offset
from g76_train import read_net
from joyrm.settled30 import evaluate
from v8_collect import digest

STREAMS = range(137950000, 137950016)
KEYS = play.NAMES
OUT = Path("results/graph137-confirm.json")


def cases(part):
    """Treat original success purely as selection. Never count it as a replication."""
    models = {
        k: read_net(play.folder(play.ARMS[k])).requires_grad_(False) for k in KEYS
    }
    rows, _ = diag.train.load(part, models["guard"])
    obs = [t for t in rows if t["win"].any()]
    if not obs:
        # Choose the earliest tied menu in at most eight distinct starts per
        # hero. Neither the selected action nor the name is used for inclusion.
        for h in diag.HEROES:
            used = set()
            for r in sorted(
                rows, key=lambda r: (r["tag"] != "a3", r["opening"], r["index"])
            ):
                if (
                    r["hero"] != h
                    or len(used) >= 8
                    or r["opening"] in used
                    or r["tag"] == "a1"
                ):
                    continue
                q = r["clear"].mean(0)
                y = r["next_clear"].mean(0)
                if np.any((q[:, None] == q) & (y[:, None] != y)):
                    obs.append(r)
                    used.add(r["opening"])
    diag.predict(models, obs)
    return {(t["hero"], t["opening"], t["index"]): t for t in obs}


def tasks(part):
    ids = vocab()
    obs = cases(part)
    result = []
    for job in bank.jobs(part):
        _, h, s, tag, idx, *_ = job
        for m in bank.read(bank.path(job))["menus"]:
            row = diag.train.thaw(m["row"])
            i = row["index"]
            if (h, s, i) not in obs:
                continue
            t = obs.pop((h, s, i))
            if m["tag"] != tag or t["tag"] != tag:
                raise ValueError("unexpected supplemented decision")
            g = bank.game(job)
            n = row["n_classes"]
            if g["trace54"][i][::2] != [row["dtype"], n]:
                raise ValueError("changed alternatives")
            start = idx if row["dtype"] == 1 else offset(g, i, False)
            for a, kind in enumerate(row["cls_kind"]):
                uid = int(row["cat"][row["cls_tok"][a], 17])
                key = name(ids[uid][1]) if kind in (1, 2, 17) else None
                data = {
                    "hero": h,
                    "opening": s,
                    "tag": tag,
                    "role": m["role"],
                    "index": i,
                    "option": a,
                    "kind": int(kind),
                    "entity": key,
                    "split": part,
                    "selection": "terminal" if t["win"].any() else "conditional",
                    "initial_first": int(t["clear"][:, a].sum()),
                    "initial_second": int(t["next_clear"][:, a].sum()),
                    "initial_wins": int(t["win"][:, a].sum()),
                    "prob": {k: float(t["dist"][k][a]) for k in KEYS},
                }
                result.append((data, job, start))
    if obs:
        raise ValueError("missing menu")
    return result


def check(task):
    data, job, start = task
    _, h, s, *_ = job
    i = data["index"]
    original = bank.game(job)
    prefix = deepcopy(original["trace54"][: i + 1])
    prefix[-1][1] = data["option"]
    wins = []
    outcomes = []
    with patch.object(late, "play", play):
        for stream in STREAMS:
            g = late.run("guard", h, s, stream, prefix)
            if any(
                g["bosses"][str(j)] != original["bosses"][str(j)] for j in range(start)
            ):
                raise ValueError("altered history")
            outcomes.append(
                bank.two_fights(g, start, int(data["tag"][1]), data["role"] == "combat")
            )
            if g["won"]:
                wins.append([stream, evaluate(g, full=True)["joy"]])
    return dict(data, wins=wins, outcomes=outcomes)


def main(n):
    torch.set_num_threads(1)
    entries = tasks("hold") + tasks("train")
    with ProcessPoolExecutor(n) as pool:
        rows = []
        for r in pool.map(check, entries):
            rows.append(r)
            print(
                r["opening"],
                r["index"],
                r["entity"],
                r["initial_wins"],
                len(r["wins"]),
                flush=True,
            )
    outcome = {
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g137_confirm.py",
                "g135_late.py",
                "g137_bank.py",
                "g137_diagnostics.py",
                "g137_train.py",
                "g29_usage.py",
                "g55_bank.py",
                "joyrm/settled30.py",
                bank.mark("hold"),
                bank.mark("train"),
            )
        },
        "actors": {k: play.stamp(k) for k in KEYS},
        "streams": list(STREAMS),
        "cases": rows,
        "initial": sum(r["initial_wins"] for r in rows),
        "trials": len(rows) * len(STREAMS),
        "wins": sum(len(r["wins"]) for r in rows),
        "joy_wins": sum(v >= 0.70 for r in rows for _, v in r["wins"]),
    }
    if OUT.exists() and json.loads(OUT.read_text()) != outcome:
        raise ValueError("conditional replay changed")
    OUT.write_text(encode(outcome) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
