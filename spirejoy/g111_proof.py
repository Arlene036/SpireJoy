"""Recompute the random lineage, the matched starts and the separate win evidence."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g110_proof as prior
from g26_eval import HEROES, encode
from g98_report import lineage
from g98_stages import PATHS
from g103_report import roots
from g105_signal import analyze
from g106_train import REPLAY, SIZE
from g110_deep import read
from g110_train import PARENT
from g111_bank import DIR, TEST, load
from g111_play import CELLS, home
from g111_train import schedule, sources
from v8_collect import digest

RESULT = Path("results/graph111-training.json")


def evidence(rows, logs):
    report = {}
    for h in HEROES:
        group = [r for r in rows if r["hero"] == h]
        w = {r["opening"] for r in group if r["best"]["won"]}
        counts = Counter()
        for r in group:
            counts.update(
                origins=1,
                initial=r["prior"],
                final=r["best"]["won"],
                trials=1 + len(r["log"]),
                capped=sum(a[-1] for a in r["log"]),
            )
        report[h] = {"search": counts}
        for k, log in logs.items():
            a = Counter()
            for b in log:
                for m in b["outcomes"]:
                    if m["hero"] != h:
                        continue
                    n = m["options"]
                    y = [w + j for w, j, *_ in m["values"]]
                    if len(y) != 4 * n:
                        raise ValueError("incomplete rewards")
                    means = [sum(y[i::n]) / 4 for i in range(n)]
                    a.update(
                        drafts=1,
                        flat=int(max(y) - min(y) <= 1e-7),
                        flat_mean=int(max(means) - min(means) <= 1e-7),
                    )
                    if max(y) - min(y) <= 1e-7 and all(z[-1] == 0 for z in m["values"]):
                        a["flat_no_clear"] += 1
                    a["flat_" + m["phase"]] += int(max(y) - min(y) <= 1e-7)
            for phase in ("late", "lead2"):
                used = set()
                for b in log:
                    d = b["all_forks"][f"{h}/{phase}"]
                    runs = [p for p in b["paired"] if p[0] == h and p[3] == phase]
                    used.add((runs[0][1], runs[0][4]))
                    a.update(
                        {
                            f"{phase}_{q}": d[q]
                            for q in (
                                "menus",
                                "options",
                                "attempts",
                                "wins",
                                "fork_wins",
                                "win_diff",
                            )
                        }
                    )
                    a[phase + "_solved"] += int(runs[0][1] in w)
                a[phase + "_distinct"] = len(used)
            report[h][k] = a
    return report


def study():
    ref = Path("results/graph110-training.json")
    reference = json.loads(ref.read_text())
    origin = lineage({k: prior.identity(p) for k, p in PATHS.items()})
    if (
        origin != reference["origin"]
        or prior.identity(PARENT) != reference["training"]["control"]["parent"]
    ):
        raise ValueError("wrong source")
    rows = load()
    held = set(TEST) | {x["opening"] for x in read(True)}
    if len(held) != 1024 or held.intersection(
        r["opening"] for r in rows + prior.manifest(False)
    ):
        raise ValueError("overlap")
    logs = {
        k: list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
        for k in CELLS
    }
    if schedule("full") != schedule("local"):
        raise ValueError("different menus")
    results = {}
    for k, log in logs.items():
        with patch.multiple(prior, home=home, TEST=TEST, sources=sources):
            result = prior.extension(k, schedule(k))
        total = Counter()
        for b, c, y in zip(log, logs["control"], logs["local"], strict=True):
            u = b["transfer"]
            if u["copies"]["mismatch"] or not any(u["shared_delta"].values()):
                raise ValueError("no shared update")
            p = u["practice106"]
            if (
                any(
                    p[t] != c["transfer"]["practice106"][t]
                    for t in ("clear", "defeat", "unique", "pool_sizes")
                )
                or p["updates"] != REPLAY
                or p["clear"] + p["defeat"] != REPLAY * SIZE
                or not 0 <= p["loss"] < 100
            ):
                raise ValueError("replay drift")
            total.update(
                {q: p[q] for q in ("updates", "clear", "defeat", "unique", "loss")}
            )
            for x, z in zip(b["paired"], y["paired"], strict=True):
                if x[1] in held or (x[0], x[2:4], x[6]) != (z[0], z[2:4], z[6]):
                    raise ValueError("different budget")
                if (k != "control" or x[3] not in ("lead2", "late")) and x[:5] != z[:5]:
                    raise ValueError("changed intervention")
        result.update(
            replay=total,
            combat_roots=roots(log),
            signal=analyze(log, HEROES),
            terminal_rule="earned111" if k == "full" else "settled30",
        )
        results[k] = result
    report = {
        "origin": origin,
        "reference": digest(ref),
        "training": results,
        "pilot": evidence(rows, logs),
        "record": digest(DIR / "index.json"),
    }
    RESULT.write_text(encode(report) + "\n")
    print("Verified", len(results), "actors")


if __name__ == "__main__":
    study()
