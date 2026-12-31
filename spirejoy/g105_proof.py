"""Verify training provenance, paired order comparisons and stage-wise evidence."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g97_report as parent
from g26_eval import HEROES, encode, identity
from g98_play import home as prior
from g98_report import lineage
from g98_stages import PATHS
from g102_train import sources as ordinary
from g103_report import roots
from g105_additional import sources as alternative
from g105_bank import TEST, read, train
from g105_extra_eval import CELLS
from g105_frontier import group
from g105_pivot import read as pivots
from g105_play import home
from g105_signal import analyze
from g105_train import make_jobs, schedule, sources

RESULT = Path("results/graph105-training.json")


def directory(k):
    return home(k) if k in CELLS else prior(k)


def extension(k, check):
    if k == "control":
        with patch.multiple(parent, home=lambda _: home("control"), sources=ordinary):
            return check("full", schedule("control"))
    id_ = "full" if k == "banked" else k
    plan = schedule(id_)
    with patch.multiple(
        parent,
        jobs=make_jobs(id_, plan),
        sources=alternative if k == "banked" else sources,
    ):
        return check(k, plan)


def schedule_inventory(k):
    arm = "full" if k == "banked" else k
    plan = schedule(arm)
    functions = make_jobs(arm, plan)
    return Counter(encode(q) for i in range(104, 128) for q in functions(None, plan, i))


def inventory():
    new = read()
    pool = group("new") + group("legacy")
    held = {x["opening"] for x in new if not train(x["opening"])}
    if held.intersection(x["opening"] for x in pool) or set(TEST).intersection(
        x["opening"] for x in pool + new
    ):
        raise ValueError("test leakage")
    out = {}
    for h in HEROES:
        blocks = {}
        for k, rows in (
            ("new_train", [r for r in new if train(r["opening"])]),
            ("transfer", [r for r in new if not train(r["opening"])]),
            ("extension", pool),
        ):
            by = [r for r in rows if r["hero"] == h]
            blocks[k] = {
                "openings": len(by),
                "attempts": sum(len(x["history"]) for x in by),
                "best_cleared": Counter(x["best"]["acts"] for x in by),
                "wins_from_retries": sum(
                    y[-1] for x in by for y in x["history"] if y[0]
                ),
                "wins_from_start": sum(
                    y[-1] for x in by for y in x["history"] if not y[0]
                ),
            }
        tests = [x for x in pivots() if x[0] == h]
        blocks["pivots"] = {
            "menus": len(tests),
            "actions": sum(x[4] for x in tests),
            "attempts": sum(2 * x[4] for x in tests),
            "wins": sum(x[5] for x in tests),
            "split": sum(x[6] > 0 for x in tests),
            "split_origins": len({x[1] for x in tests if x[6]}),
            "caps": sum(x[7] for x in tests),
        }
        out[h] = blocks
    return out


def study():
    old = parent.extension
    with patch.multiple(
        parent,
        home=directory,
        TEST=TEST,
        NEW=CELLS,
        extension=lambda k, _: extension(k, old),
    ):
        results = parent.verify_training()
    weights = {k: identity(v) for k, v in PATHS.items()}
    if (
        weights["start"] != results["practice"]["weights"]["0"]
        or weights["joy64"] != results["practice"]["weights"]["64"]
        or weights["win64"] != results["binary"]["weights"]["64"]
    ):
        raise ValueError("initialization drift")
    proof = lineage(weights)
    coverage = inventory()
    if (
        not schedule_inventory("full")
        == schedule_inventory("shuffled")
        == schedule_inventory("banked")
    ):
        raise ValueError("altered menu, stream or search setting")
    logs = {
        k: list(
            map(json.loads, (directory(k) / "train.jsonl").read_text().splitlines())
        )
        for k in CELLS
    }
    held = {x["opening"] for x in read() if not train(x["opening"])}
    for k, log in logs.items():
        if any(r[1] in held for b in log for r in b["paired"]):
            raise ValueError("transfer leakage")
        t = results[k]
        t["combat_roots"] = roots(log)
        t["signal"] = analyze(log, HEROES)
        t["paid"] = k == "banked"
        for b, c in zip(log, logs["control"], strict=True):
            for a, d in zip(b["paired"], c["paired"], strict=True):
                if a[3] not in ("late", "lead2") and a[:5] + a[6:] != d[:5] + d[6:]:
                    raise ValueError("changed comparison")
        checks = Counter()
        for b in log:
            checks.update(b["transfer"]["copies"])
            if not any(b["transfer"]["shared_delta"].values()):
                raise ValueError("frozen shared transfer")
        if not checks["duplicate"] or checks["mismatch"]:
            raise ValueError("bad count input")
        t["copies"] = checks
    if any(
        logs["banked"][0][field] != logs["full"][0][field]
        for field in ("source", "paired", "maxerr", "all_forks", "fixed")
    ):
        raise ValueError("different initial batch")
    for a, b in zip(logs["banked"], logs["full"], strict=True):
        if any(
            x[:5] + x[6:] != y[:5] + y[6:]
            for x, y in zip(a["paired"], b["paired"], strict=True)
        ):
            raise ValueError("different restart conditions")
    scores = {h: Counter() for h in HEROES}
    for row in logs["banked"]:
        for h, v in row["transfer"]["reward_comparison"].items():
            scores[h].update(v)
    if any(c["joy_loss"] for c in scores.values()):
        raise ValueError("non-monotone banked return")
    out = {
        "training": results,
        "origin": proof,
        "inventory": coverage,
        "rescored": scores,
    }
    RESULT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    study()
