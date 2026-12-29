"""Validate the full history, paired starts, and independent panels before publishing."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS
from g46_report import stages
from g65_report import losses, reach
from g73_report import aligned, timing
from g75_report import use
from g76_train import files
from g83_train import SAVES, birth
from g86_warm import folder as pre_folder
from g86_warm import lock as pre_lock
from g87_schedule import FROZEN, curriculum
from g88_bank import INDEX, load, subset
from g89_eval import file, read
from g89_picks import PAIRS as CONTRASTS
from g89_play import ARMS, KEYS, NEW, PRE, STEPS, TEST, home, stamp
from g89_policy import REPEATS, SIZE
from g89_train import BIN, sources
from v8_collect import digest


def rows(k):
    return list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))


def training_record(k):
    if k not in NEW:
        from g88_report import training_record as prior

        return prior(k)
    binary = False
    base = pre_folder(binary)
    warm = json.loads((base / "complete.json").read_text())
    root = home(k)
    m = json.loads((root / "complete.json").read_text())
    if (
        m["actor"] != k
        or m["log"] != digest(root / "train.jsonl")
        or m["sources"] != sources()
        or m["plan"] != digest(FROZEN)
        or m["warm"] != digest(base / "complete.json")
        or warm["sources"] != pre_lock()
        or warm["binary"] != binary
        or any(digest(base / p) != v for p, v in warm["files"].items())
        or any(m["weights"][j] != v for j, v in warm["weights"].items())
        or m["runner"] != digest(BIN)
        or m["pre_runner"] != digest(BIN)
    ):
        raise ValueError("different training files")
    with TemporaryDirectory() as d:
        net = birth(k)
        if net.export(Path(d)) != m["weights"]["0"]:
            raise ValueError("different random initialization")
    plan = curriculum()
    if set(TEST).intersection(s for group in plan for _, s, *_ in group):
        raise ValueError("training overlapped evaluation")
    tensors = {}
    for i in SAVES:
        path = root / f"step{i}"
        if files(path) != m["weights"][str(i)]:
            raise ValueError("different export")
        tensors[str(i)] = digest(path / "scratch.pt")
    bank = load()
    if result("bank")[0]["index"] != digest(INDEX) or set(TEST).intersection(
        r["opening"] for r in bank
    ):
        raise ValueError("unverified training bank")
    records = rows(k)
    phases = {"pre": Counter(), "joint": Counter()}
    if records[:PRE] != list(
        map(json.loads, (base / "train.jsonl").read_text().splitlines())
    ):
        raise ValueError("warm history mismatch")
    counts86 = {}
    seen86 = Counter()
    seen = 0
    for i, r in zip(range(STEPS), records, strict=True):
        pre = i < PRE
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or (i in SAVES and r["source"] != (m["weights"][str(i)]))
            or r["source"]["edges"] != m["weights"]["0"]["edges"]
            or sum(bool(x[3]) for x in plan[i]) != (0 if pre else 10)
            or r["reward"] != ("W" if binary else "J/2" if pre else "(J+W)/2")
            or ("replay" in r) == (pre or binary)
            or len(r["outcomes"]) != r["used_drafts"]
        ):
            raise ValueError("inconsistent batch")
        dest = phases["pre" if pre else "joint"]
        dest.update(
            {
                t: r[t]
                for t in (
                    "sweeps",
                    "options",
                    "steps",
                    "observed_drafts",
                    "used_drafts",
                )
            }
        )
        for item in r["outcomes"]:
            n = item["options"]
            x = np.asarray(item["values"]).reshape(1 if pre else 4, n, 6)
            if not np.isfinite(x).all():
                raise ValueError("missing value")
            dest.update(
                draft_rollouts=x[:, :, 0].size,
                draft_wins=int(x[:, :, 0].sum()),
                draft_changes=int(np.ptp(x[:, :, 0].mean(0)) > 0),
            )
        if not pre:
            t = r["transfer"]
            expected_raw = 0 if k == "self" else 2 * (1 + (i - PRE) // 16)
            u = r["orders"]
            if (
                t["pairs_raw"] != expected_raw
                or bool(t["raw"]) != bool(expected_raw)
                or not 0 < t["eligible"] <= t["assisted"]
                or len(t["loss"]) != REPEATS
                or not np.isfinite(t["loss"]).all()
                or not np.isfinite(u["loss"]).all()
                or (k != "full" and u["loss"])
                or len(u["loss"]) > r["steps"]
                or u["positive"] + u["negative"] > r["used_drafts"]
            ):
                raise ValueError("training context audit failed")
            dest.update(
                raw_pairs=expected_raw,
                raw_moves=t["raw"],
                assisted_moves=t["assisted"],
                eligible_moves=t["eligible"],
                transfer_steps=REPEATS,
                teacher_targets=min(SIZE, t["eligible"]) * REPEATS,
                stop_better=u["positive"],
                take_better=u["negative"],
                ordering_steps=len(u["loss"]),
            )
            for key, c in r["availability"].items():
                counts86.setdefault(key, Counter()).update(c)
            fresh = subset(bank, 8, i - PRE)
            c = r["availability"]["bank/lead88"]
            if c != {
                "menus": len(fresh),
                "streams": len(fresh),
                "options": sum(q["n"] for q in fresh),
                "missing": sum(q["status"] == "unknown" for q in fresh),
                "informative": sum(q["status"] == "live" for q in fresh),
            }:
                raise ValueError("incorrect practice records")
            dest.update(extra_attempts=c["options"])
            if len(r["availability"]) != 5 or any(
                row["streams"] != 1 or row["menus"] != 1
                for name, row in r["availability"].items()
                if name != "bank/lead88"
            ):
                raise ValueError("missing online alternatives")
            aux = r.get("aux86", {})
            if set(aux) != {"combat"}:
                raise ValueError("different treatment")
            for family, item in aux.items():
                n = sum(
                    c["informative"]
                    for key, c in r["availability"].items()
                    if ("/lead" in key) == (family == "combat")
                )
                if (
                    n != item["new"]
                    or item["used"] != n + min(16, seen86[family])
                    or len(item["loss"]) != (r["steps"] if item["used"] else 0)
                    or not np.isfinite(item["loss"]).all()
                ):
                    raise ValueError("pair loss audit")
                seen86[family] += n
                dest.update({family + "_replayed": item["used"] - n})
            for counts in r["forks"].values():
                dest.update(
                    {key: counts[key] for key in ("attempts", "wins", "pairs", "caps")}
                )
            u = r["replay"]
            if (
                u["old"] != min(seen, 22)
                or u["total"] != seen + u["new"]
                or u["new"] > r["used_drafts"]
                or len(u["ce"]) != r["steps"]
                or not np.isfinite(u["ce"]).all()
            ):
                raise ValueError("wrong replay schedule")
            dest.update(current=u["new"], old=u["old"])
            seen = u["total"]
    return {
        **m,
        "availability": counts86,
        "tensors": tensors,
        "phases": phases,
        "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "maxerr": max(r["maxerr"] for r in records),
    }


def result(tag):
    version = 88 if tag in ("bank", "fights") else 89
    p = Path(f"results/graph{version}-" + tag + ".json")
    return json.loads(p.read_text()), digest(p)


def signal(arm):
    # Full clears in restored continuations are training evidence only.
    out = {h: Counter() for h in HEROES}
    for batch in rows(arm)[PRE:]:
        for r in batch["outcomes"]:
            wins = np.asarray(r["values"]).reshape(4, r["options"], 6)[:, :, 0]
            out[r["hero"]].update(
                menus=1,
                rollouts=wins.size,
                wins=int(wins.sum()),
                distinct=int(np.ptp(wins.mean(0)) > 0),
                alternate=int(np.ptp(wins[1:].mean(0)) > 0),
            )
        for name, vals in batch["forks"].items():
            h, k = name.split("/")
            if k not in ("lead1", "lead2", "boss"):
                continue
            for j in ("pairs", "options", "fork_wins", "win_diff", "wins"):
                out[h][k + "_" + j] += vals[j]
    return out


def main():
    data = {k: read(k) for k in ARMS}
    if len(set(TEST)) != len(TEST) or len(TEST) != 1000:
        raise ValueError("wrong evaluation split")
    vocab = load_vocab()
    summary = {
        k: {h: cell(rs, vocab) for h, rs in by.items()} for k, by in data.items()
    }
    training = {k: training_record(k) for k in KEYS}
    if (
        len(
            {
                tuple(m["weights"]["0"][t] for t in ("build", "combat"))
                for m in training.values()
            }
        )
        != 1
    ):
        raise ValueError("different starts")
    pre = rows("dense")[:PRE]
    if any(rows(k)[:PRE] != pre for k in NEW):
        raise ValueError("different stage one")
    a, b = rows("dense")[PRE], rows("self")[PRE]
    if any(a[k] != b[k] for k in ("source", "forks", "outcomes")):
        raise ValueError("unmatched first batch")
    a, b = rows("fade")[PRE], rows("full")[PRE]
    if any(a[t] != b[t] for t in ("source", "forks", "outcomes", "availability")):
        raise ValueError("different ramp starts")
    audit, verified = result("audit")
    if audit["panel"] != result("panel")[1] or any(
        audit["parity"][k]["actor"] != stamp(k) for k in ARMS
    ):
        raise ValueError("different actors")
    usage = {
        k: {"records": digest(file(k)), "heroes": {h: use(rs) for h, rs in by.items()}}
        for k, by in data.items()
    }
    Path("results/graph89-usage.json").write_text(encode(usage) + "\n")
    choices = {
        "source": digest(file("full")),
        "audit": verified,
        "panel": audit["panel"],
        "heroes": {h: r["fresh"]["changes"] for h, r in audit["heroes"].items()},
    }
    Path("results/graph89-choices.json").write_text(encode(choices) + "\n")
    report = {
        "source": digest(Path(__file__)),
        "second": {
            k: {h: losses(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "cells": summary,
        "boss3": {k: {h: reach(rs) for h, rs in by.items()} for k, by in data.items()},
        "stages": {
            k: {h: stages(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "timing": {k: {h: timing(rs) for h, rs in z.items()} for k, z in data.items()},
        "paired_records": {
            k: {h: aligned(data["dense"][h], data[k][h]) for h in HEROES}
            for k in ARMS
            if k != "dense"
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
                    "pools": sum((Counter(r["audit"]) for r in rs), Counter()),
                    "resource": sum((Counter(r["resource48"]) for r in rs), Counter()),
                    "discard_windows": sum(
                        (Counter(r["choices44"]) for r in rs), Counter()
                    ),
                }
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in CONTRASTS
        },
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": verified,
        "early_exits": {
            k: {
                h: Counter(r["stop"] for r in rs if not r["act1"])
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "bank": result("bank")[1],
        "fights": result("fights")[1],
        "signal": result("signal")[1],
        "training": training,
        "threshold70": {
            k: {
                h: sum(bool(r["won"]) and r["complete_j"] >= 0.70 for r in rs)
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "signal_by_hero": {k: signal(k) for k in KEYS},
        "panel": result("panel")[1],
    }
    Path("results/graph89.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
