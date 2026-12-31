"""Validate random lineage, optimizer boundaries, and exact training pairs."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g110_proof as prior
import g116_ablation as secondary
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
from g115_start import audit
from g116_play import CELLS, TEST, home
from g116_train import sources
from v8_collect import digest

RESULT = Path("results/graph116-training.json")


def validate(logs, held):
    plan = schedule("full")
    if schedule("local") != plan:
        raise ValueError("changed curriculum")
    results = {}
    for k, log in logs.items():
        with patch.multiple(
            prior,
            home=lambda _, key=k: (
                secondary.ROOT / "control" if key == "noorder" else home(key)
            ),
            TEST=TEST,
            sources=secondary.sources if k == "noorder" else sources,
        ):
            result = prior.extension("control" if k == "noorder" else k, plan)
        total = Counter()
        drift = []
        for b, y in zip(log, logs["local"], strict=True):
            u = b["transfer"]
            if u["copies"]["mismatch"] or (
                any(u["shared_delta"].values()) != (k != "full")
            ):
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
            if not 0 <= d < float("inf") or ((k in ("control", "noorder")) != (d > 0)):
                raise ValueError("unexpected update scope")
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
            routing=drift_summary(k, log),
            reproduction=reproduce(k, log, result["weights"]),
        )
        results[k] = result
    return results


def reproduce(k, log, weights):
    if k in ("full", "noorder"):
        return None
    path = Path("runs/g112") / {"control": "local", "local": "full"}[k]
    old = [json.loads(b) for b in (path / "train.jsonl").read_text().splitlines()]
    if prior.identity(path / "step176") != weights:
        raise ValueError("different end weights")
    for x, y in zip(old, log, strict=True):
        cleaned = dict(
            y, transfer={a: b for a, b in y["transfer"].items() if a != "probe"}
        )
        if cleaned != x:
            raise ValueError("non-identical rerun")
    return {
        "actor": path.name,
        "batches": len(old),
        "log": digest(path / "train.jsonl"),
    }


def drift_summary(k, log):
    phases = ["joint", "live", "archive"]
    out = {}
    for h in HEROES:
        out[h] = {}
        for i, mode in enumerate(["net", "graph"]):
            first = log[0]["transfer"]["probe"]["entry"][h]["skip"][i]
            last = first
            stats = {phase: Counter() for phase in phases}
            for row in log:
                p = row["transfer"]["probe"]
                if last != p["entry"][h]["skip"][i]:
                    raise ValueError("missing transition")
                for phase in phases:
                    info = p[phase][h]
                    rate = info["skip"][i]
                    delta = rate - last
                    tv = info["tv"][i]
                    flips = info["flips"][i]
                    fixed = (phase == "live" and k == "full") or (
                        phase == "archive" and k in ("local", "full")
                    )
                    if not (
                        info["n"] == 160
                        and 0 <= rate <= 1
                        and abs(delta) <= tv + 1e-6
                        and tv <= 1.000001
                        and 0 <= flips <= 160
                    ) or (fixed and (delta or tv or flips)):
                        raise ValueError("bad probe")
                    stats[phase].update(
                        net=delta,
                        abs=abs(delta),
                        up=int(delta > 0),
                        down=int(delta < 0),
                        flips=flips,
                        tv=tv,
                    )
                    last = rate
            if abs(last - first - sum(v["net"] for v in stats.values())) > 1e-8:
                raise ValueError("unaccounted change")
            out[h][mode] = {
                "entry": first,
                "exit": last,
                "phases": stats,
                "batches": len(log),
            }
    return out


def comparison():
    import g115_proof

    with patch.object(g115_proof, "TEST", TEST):
        return g115_proof.comparison()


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
    logs["noorder"] = [
        json.loads(x)
        for x in (secondary.ROOT / "control/train.jsonl").read_text().splitlines()
    ]
    if any(b["orders"]["loss"] for b in logs["noorder"]) or not any(
        b["orders"]["loss"] for b in logs["control"]
    ):
        raise ValueError("incorrect ordering control")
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
