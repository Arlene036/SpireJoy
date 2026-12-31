"""Reproduce the start state, budget, pilot assignment and paired training diagnostics."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode, identity
from g97_report import REPEATS, fork_signal, forks, influence, split_evidence
from g98_report import lineage
from g98_stages import PATHS
from g103_report import roots
from g105_signal import analyze
from g106_bank import manifest
from g106_train import REPLAY, SIZE
from g110_deep import read
from g110_plan import PLAN, consistency, inspect
from g110_play import CELLS, TEST, home
from g110_train import PARENT, jobs, schedule, sources
from v8_collect import digest

RESULT = Path("results/graph110-training.json")
EXTRA = 24


def extension(k, plan):
    root = home(k)
    info = json.loads((root / "complete.json").read_text())
    path = root / "train.jsonl"
    if (
        info["actor"] != k
        or info["files"] != sources(k)
        or info["log"] != digest(path)
        or info["weights"] != identity(root / "step176")
        or info["tensor"] != digest(root / "step176/scratch.pt")
    ):
        raise ValueError("changed continuation")
    batches = list(map(json.loads, path.read_text().splitlines()))
    parent = identity(PARENT)
    if (
        len(batches) != EXTRA
        or batches[0]["source"] != parent
        or any(info["weights"][t] == parent[t] for t in ("combat", "build"))
    ):
        raise ValueError("bad transfer")
    starts = Counter()
    wins = Counter()
    branches = Counter()
    for i, b in enumerate(batches, 104):
        t = b["transfer"]
        if (
            b["step"] != i + 49
            or b["reward"] != "(J+W)/2"
            or not np.isfinite(b["maxerr"])
            or b["maxerr"] > 5e-4
            or len(t["conditional"]) != REPEATS
            or not np.isfinite(t["conditional"]).all()
            or not b["steps"]
        ):
            raise ValueError("partial training")
        for pair, job in zip(b["paired"], jobs(root, plan, i), strict=True):
            _, h, s, stream, cut, _, kind, mode, _ = job
            if (
                pair[:5] != [h, s, stream, kind, len(cut)]
                or pair[6] != (mode == "raw")
                or s in TEST
            ):
                raise ValueError(("unpaired opening", i, pair, kind, mode))
            cell = h + ("/restored" if cut else "/fresh")
            starts[cell] += 1
            wins[cell] += pair[5]
        for rec in b["all_forks"].values():
            branches.update(rec)
    if branches["wins"] != sum(wins.values()):
        raise ValueError("inconsistent wins")
    info.update(
        parent=parent,
        updates=len(batches),
        starts=starts,
        wins=wins,
        branches=branches,
        maxerr=max(x["maxerr"] for x in batches),
        excluded=sum(x["fixed"] for x in batches),
        fork_signal=fork_signal(batches),
        split={h: split_evidence(batches, h) for h in HEROES},
        labels={h: influence(batches, h) for h in HEROES},
        menus={h: forks(batches, h) for h in HEROES},
    )
    return info


def progress(logs, probes):
    out = {}
    for (h, j, act), (s, a, b, results, chosen, _room) in probes.items():
        key = h + "/lead" + str(act - 1)
        d = out.setdefault(key, Counter())
        d.update(
            groups=1,
            changes=int(a != b),
            trials=6,
            branches=sum(len(v) for menu in results for v in menu),
        )
        if (a != b) != (chosen != 0):
            raise ValueError("wrong intervention")
        for k, menu, at in [("local", results[0], a), ("full", results[chosen], b)]:
            step = logs[k][j]
            entry = step["transfer"]["combat_roots"][key]
            pair = [
                p for p in step["paired"] if p[0] == h and p[3] == key.split("/")[1]
            ]
            n = len(menu[0])
            values = entry["outcomes"]
            if (
                len(pair) != 2
                or any(p[1] != s or p[4] != at for p in pair)
                or len(values) != n
            ):
                raise ValueError("wrong pilot transfer")
            w, c, l = consistency(menu)
            d.update(
                {
                    k + "_stable_clear": int(c > 0),
                    k + "_stable_progress": int(l > 0),
                    k + "_stable_win": int(w > 0),
                    k + "_censored": int(c < 0),
                }
            )
            for cohort in ["all", "replaced" if chosen else "retained"]:
                t = k + "_" + cohort + "_"
                if any(v[2] is None for v in values):
                    d[t + "unknown"] += 1
                    continue
                d.update(
                    {
                        t + "n": 1,
                        t + "actions": n,
                        t + "clear": int(len({x[2] for x in values}) > 1),
                        t + "progress": int(len({x[3] for x in values}) > 1),
                        t + "wins": sum(x[0] for x in values),
                    }
                )
    return out


def study():
    previous = Path("results/graph109-training.json")
    ref = json.loads(previous.read_text())
    start = ref["training"]["control"]
    if (
        start["weights"] != identity(PARENT)
        or start["tensor"] != digest(PARENT / "scratch.pt")
        or start["log"] != digest(PARENT.parent / "train.jsonl")
    ):
        raise ValueError("wrong parent")
    weights = {k: identity(v) for k, v in PATHS.items()}
    origin = lineage(weights)
    if origin != ref["origin"] or any(
        weights[k] != ref["training"][arm]["weights"][n]
        for k, arm, n in [
            ("start", "practice", "0"),
            ("joy64", "practice", "64"),
            ("win64", "binary", "64"),
        ]
    ):
        raise ValueError("origin mismatch")
    rows = read(False)
    held = set(TEST) | {x["opening"] for x in read(True)}
    if len(held) != len(TEST) + 24 or held.intersection(
        r["opening"] for r in rows + manifest(False)
    ):
        raise ValueError("overlap with held panel")
    logs = {
        k: list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
        for k in CELLS
    }
    results = {}
    for k, log in logs.items():
        r = results[k] = extension(k, schedule(k))
        total = Counter()
        for b, c, y in zip(log, logs["control"], logs["local"], strict=True):
            u = b["transfer"]
            if u["copies"]["mismatch"] or not any(u["shared_delta"].values()):
                raise ValueError("copies or no shared update")
            p = u["practice106"]
            if (
                any(
                    p[t] != c["transfer"]["practice106"][t]
                    for t in ("clear", "defeat", "unique", "pool_sizes")
                )
                or p["updates"] != REPLAY
                or p["defeat"] + p["clear"] != REPLAY * SIZE
                or not 0 <= p["loss"] < 100
            ):
                raise ValueError("replay drift")
            total.update(
                {
                    key: p[key]
                    for key in ("updates", "defeat", "clear", "unique", "loss")
                }
            )
            for x, z in zip(b["paired"], y["paired"], strict=True):
                if x[1] in held or (x[0], x[2:4], x[6]) != (z[0], z[2:4], z[6]):
                    raise ValueError("different schedule")
                if (k != "control" or not x[4]) and (
                    x[1] != z[1] or (x[3] not in ("lead1", "lead2") and x[4] != z[4])
                ):
                    raise ValueError("unpaired controls")
        r["replay"] = total
        r["combat_roots"] = roots(log)
        r["signal"] = analyze(log, HEROES)
    panel = progress(logs, inspect(rows))
    record = {
        "origin": origin,
        "reference": digest(previous),
        "training": results,
        "pilot": panel,
        "record": digest(PLAN),
    }
    RESULT.write_text(encode(record) + "\n")
    print(
        "checked",
        len(logs),
        "actors",
        sum(v["branches"] for v in panel.values()),
        "pilot branches",
    )


if __name__ == "__main__":
    study()
