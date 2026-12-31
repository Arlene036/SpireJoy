"""Validate random lineage, optimizer boundaries, and exact training pairs."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g110_proof as prior
from g26_eval import HEROES, encode
from g86_warm import folder
from g87_schedule import FROZEN, curriculum
from g90_train import BIN, PRE_BIN
from g92_train import sources as original
from g98_report import lineage
from g98_stages import PATHS
from g103_report import roots
from g105_signal import analyze
from g106_train import REPLAY, SIZE
from g111_bank import load as witnesses
from g111_proof import evidence
from g111_train import schedule
from g112_bank import load
from g112_train import sources as previous
from g115_bridge import sources as control
from g115_play import CELLS, TEST, home
from g115_start import audit
from g115_train import sources
from v8_collect import digest

RESULT = Path("results/graph115-training.json")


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
            sources=previous if k == "local" else sources,
        ):
            result = prior.extension(k, plan)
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
            terminal_rule={
                "control": "(W+J)/2",
                "local": "(W+0.90*K+0.10*J)/2",
                "full": "(W+recent)/2",
            }[k],
        )
        results[k] = result
    return results


def compare_stage(root, binary, plan):
    warm = folder(binary)
    m = json.loads((root / "complete.json").read_text())
    log = root / "train.jsonl"
    lines = log.read_text().splitlines(keepends=True)
    if (
        m["actor"] != "practice"
        or m["plan"] != digest(FROZEN)
        or m["pre_runner"] != digest(PRE_BIN)
        or m["runner"] != digest(BIN)
        or m["code"] != digest(Path("g90_train.py"))
        or m["sources"] != (control if binary else original)("practice")
        or m["log"] != digest(log)
        or m["warm"] != digest(warm / "complete.json")
        or "".join(lines[:64]) != (warm / "train.jsonl").read_text()
        or len(lines) != 128
        or any(
            m["weights"][str(i)] != prior.identity(root / f"step{i}")
            for i in (0, 64, 128)
        )
    ):
        raise ValueError("invalid stage boundary")
    summaries = Counter()
    errors = []
    for i, b in enumerate(map(json.loads, lines[64:]), 64):
        starts = {(r[0], r[1]) for r in plan[i]}
        if (
            b["step"] != i + 1
            or b["reward"] != "(J+W)/2"
            or b["steps"] != 2
            or b["maxerr"] >= 5e-4
            or len(b["transfer"]["conditional"]) != 48
            or any((x["hero"], x["opening"]) not in starts for x in b["outcomes"])
            or (str(i) in m["weights"] and b["source"] != m["weights"][str(i)])
        ):
            raise ValueError("unexpected second stage")
        errors.append(b["maxerr"])
        summaries.update(
            steps=b["steps"],
            slots=len(plan[i]),
            updates=len(b["transfer"]["conditional"]),
        )
        for item in b["forks"].values():
            summaries.update(
                {
                    k: item[k]
                    for k in ("wins", "fork_wins", "attempts", "options", "menus")
                }
            )
    return dict(
        summaries,
        maxerr=max(errors),
        weights=m["weights"],
        log=m["log"],
        warm=m["warm"],
        complete=digest(root / "complete.json"),
    )


def comparison():
    plan = curriculum()
    if len(plan) != 128 or set(TEST).intersection(
        x[1] for batch in plan for x in batch
    ):
        raise ValueError("problem with paired evaluation")
    a = compare_stage(Path("runs/g92/practice"), False, plan)
    b = compare_stage(Path("runs/g115/bridge/practice"), True, plan)
    if (
        a["weights"]["0"] != b["weights"]["0"]
        or a["weights"]["64"] == b["weights"]["64"]
    ):
        raise ValueError("wrong initial state or duplicate pretraining")
    return {"practice": a, "bridge": b, "plan": digest(FROZEN)}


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
    if any("correction" in b["transfer"] for seq in logs.values() for b in seq):
        raise ValueError("unexpected ranking intervention")
    warm = audit()
    p = Path("results/graph115-start.json")
    if warm != json.loads(p.read_text()) or not (
        warm["same_parameters"]
        and warm["same_optimizer"]
        and warm["same_outcomes"]
        and not warm["different_inputs"]
        and warm["observed"][1::2] == [0, 0]
    ):
        raise ValueError("mixed control requires its own continuation")
    report = {
        "mixed": digest(p),
        "matched": comparison(),
        "origin": origin,
        "reference": digest(ref),
        "training": validate(logs, held),
        "pilot": evidence(rows, logs),
    }
    RESULT.write_text(encode(report) + "\n")
    print("Validated random initialization, reward paths and training budget")


if __name__ == "__main__":
    study()
