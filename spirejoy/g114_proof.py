"""Validate random lineage, optimizer boundaries, and exact training pairs."""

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
from g111_bank import load as witnesses
from g111_proof import evidence
from g111_train import schedule
from g112_bank import load
from g113_bank import path
from g113_train import sources as fork
from g114_bank import BASE, TEST
from g114_play import CELLS, home
from g114_train import INTERVAL, PER_HERO, groups, sizes, sources
from v8_collect import digest

RESULT = Path("results/graph114-training.json")


def validate(logs, held):
    plan = schedule("full")
    if schedule("local") != plan:
        raise ValueError("changed curriculum")
    results = {}
    for k, log in logs.items():
        with patch.multiple(
            prior,
            home=lambda _, key=k: home(key),
            TEST=TEST,
            sources=fork if k == "control" else sources,
        ):
            result = prior.extension("full" if k == "control" else k, plan)
        total = Counter()
        drift = []
        for b, y in zip(log, logs["local"], strict=True):
            u = b["transfer"]
            if u["copies"]["mismatch"] or not any(u["shared_delta"].values()):
                raise ValueError("invalid shared updates")
            p = u["practice106"]
            if (
                p["updates"] != REPLAY
                or p["clear"] + p["defeat"] != REPLAY * SIZE
                or not 0 <= p["loss"] < 100
            ):
                raise ValueError("replay budget")
            if any(
                p[t] != y["transfer"]["practice106"][t]
                for t in ("clear", "defeat", "unique", "pool_sizes")
            ):
                raise ValueError("different offline experience")
            d = u["shared_archive_max"]
            if not 0 < d < float("inf"):
                raise ValueError("shared encoder frozen")
            drift.append(d)
            total.update(
                {q: p[q] for q in ("updates", "clear", "defeat", "unique", "loss")}
            )
            for x, z in zip(b["paired"], y["paired"], strict=True):
                if x[1] in held or x[:5] != z[:5] or x[6] != z[6]:
                    raise ValueError("mismatched starts")
        result.update(
            replay=total,
            pool=p["pool_sizes"],
            archive_drift=drift,
            combat_roots=roots(log),
            signal=analyze(log, HEROES),
            terminal_rule="(W+0.90*K+0.10*J)/2",
        )
        results[k] = result
    return results


def study():
    ref = Path("results/graph111-training.json")
    reference = json.loads(ref.read_text())
    origin = lineage({k: prior.identity(p) for k, p in PATHS.items()})
    if (
        origin != reference["origin"]
        or prior.identity(prior.PARENT) != reference["training"]["full"]["parent"]
    ):
        raise ValueError("wrong source")
    rows = witnesses()
    held = set(TEST) | {r["opening"] for g in load("hold").values() for r in g}
    fit = {r["opening"] for g in load("train").values() for r in g}
    if (
        len(held) != 1128
        or len(fit) != 256
        or fit & held
        or (held | fit).intersection(r["opening"] for r in rows + prior.manifest(False))
    ):
        raise ValueError("overlap")
    logs = {
        k: list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
        for k in CELLS
    }
    pools = sizes(groups())
    corrections = []
    for k, log in logs.items():
        for record in log:
            t = record["transfer"]
            if k == "control":
                old = t["correction"]
                if (
                    "per_task" in old
                    or old["rows"] != REPLAY // INTERVAL * len(HEROES) * PER_HERO
                ):
                    raise ValueError("unmatched old budget")
                continue
            if k == "local":
                if "correction" in t:
                    raise ValueError("contaminated control")
                continue
            c = t["correction"]
            if (
                c["pools"] != pools
                or c["updates"] != REPLAY // INTERVAL
                or not 0 < c["distinct"] <= c["rows"]
                or c["rows"] != c["updates"] * len(HEROES) * PER_HERO
                or set(c["per_task"]) != {"clear", "joy"}
                or any(not 0 < v < 2 for v in c["per_task"].values())
                or abs(sum(c["per_task"].values()) / 2 - c["loss"]) > 1e-8
            ):
                raise ValueError("ranking budget")
            corrections.append(c)
    report = {
        "corrections": corrections,
        "bank": digest(path("train")),
        "replication": digest(BASE / "train.json"),
        "origin": origin,
        "reference": digest(ref),
        "training": validate(logs, held),
        "pilot": evidence(rows, logs),
    }
    RESULT.write_text(encode(report) + "\n")
    print("Validated paired training and shared-block ranking updates")


if __name__ == "__main__":
    study()
