"""Audit the two-stage lineage and report only complete paired, floor-one starts."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g90_report
import g91_report as previous
import g92_report as controls
import g93_exam
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g66_picks import counts
from g75_report import use
from g85_conflict import coverage
from g86_picks import common_size
from g87_schedule import FROZEN, curriculum
from g88_bank import load
from g90_credit import analyze
from g91_report import COMMUNITY, LEXICON, PRE, ROOT, STEPS, describe, outcome
from g92_match import LEVELS, measure, project
from g92_policy import REPEATS, SIZE
from g92_signal import exposure, influence
from g93_eval import file, read
from g93_play import ARMS, KEYS, PAIRS, TEST, home, stamp
from g93_survival import preference
from g93_train import NEW, sources
from v8_collect import digest


def forks(batches, hero):
    """Count changes of the top set. (Opening, offset) can merge distinct states."""
    totals = Counter()
    varied = set()
    seen = set()
    for batch in batches:
        for item in batch["outcomes"]:
            if item["hero"] != hero:
                continue
            key = (item["opening"], item["at"])
            seen.add(key)
            v = np.asarray(item["values"]).reshape(4, item["options"], 6).mean(0)
            w, j = v[:, 0], v[:, 1]
            best = j >= j.max() - 1e-9
            joint = w + j >= (w + j).max() - 1e-9
            if np.ptp(w) > 0:
                varied.add(key)
            totals.update(
                menus=1,
                changes=int(not np.array_equal(best, joint)),
                disjoint=int(not (best & joint).any()),
                third=int(item["act"] == 3),
            )
    return dict(
        totals,
        offsets=len(seen),
        varying_offsets=len(varied),
        varying_openings=len({s for s, _ in varied}),
    )


def concordance(batches):
    """Retrospective agreement on the same held streams, normalized per menu.

    Logs summarize missingness by hero/act. Exclude the entire cell of a batch
    when a stream was missing, as the missing action cannot be identified.
    """
    cells = {}
    for b in batches:
        counts = b["survival"]["counts"]
        for m in b["outcomes"]:
            act = m["act"]
            k = f"{m['hero']}/{act}"
            c = cells.setdefault(k, Counter())
            if counts[k]["missing"]:
                c["unknown"] += 1
                continue
            y = np.asarray(m["values"]).reshape(4, m["options"], 6)
            options = [
                {
                    "streams": [
                        {"local": z[5], "won": z[0], "acts": z[2], "next_clear": 1}
                        for z in trial
                    ]
                }
                for trial in y.transpose(1, 0, 2)
            ]
            weights, _ = preference(options, act)
            if weights is None:
                continue
            w = weights.numpy().astype(float)
            v = y[1:].mean(0)
            joint = v[:, 0] + v[:, 1]
            d = joint[:, None] - joint[None, :]
            c.update(
                informative=1,
                conflict=float(w[d < -1e-8].sum()),
                aligned=float(w[d > 1e-8].sum()),
                gap=float((w * d).sum()) / 2,
            )
    return cells


def survival(history):
    counts = {}
    past = 0
    repeats = 0
    losses = []
    for step in history:
        v = step["survival"]
        if (
            sum(x["menus"] for x in v["counts"].values()) != step["used_drafts"]
            or v["new"] != sum(x["informative"] for x in v["counts"].values())
            or v["past"] != min(16, past)
            or len(v["loss"]) != (step["steps"] if v["new"] + past else 0)
            or not np.isfinite(v["loss"]).all()
        ):
            raise ValueError("wrong auxiliary targets")
        for k, c in v["counts"].items():
            if (
                c["valid"] + c["missing"] != 3 * c["menus"]
                or c["informative"] > c["menus"]
            ):
                raise ValueError("invalid survival evidence")
            counts.setdefault(k, Counter()).update(c)
        past += v["new"]
        repeats += v["past"]
        losses.extend(v["loss"])
    return {
        "concordance": concordance(history),
        "counts": counts,
        "informative": past,
        "replayed": repeats,
        "updates": len(losses),
        "mean_loss": float(np.mean(losses)) if losses else None,
    }


def training(k):
    if k not in NEW:
        return controls.training(k)
    with patch.multiple(
        g90_report,
        home=home,
        NEW=NEW,
        TEST=TEST,
        sources=lambda: sources(k),
        REPEATS=REPEATS,
        FROZEN=FROZEN,
        curriculum=curriculum,
    ):
        meta = g90_report.training_record(k)
    batches = list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))
    if len(batches) != STEPS:
        raise ValueError("partial history")
    joint = batches[PRE:]
    if batches[:PRE] != previous.history("shared")[:PRE]:
        raise ValueError("different pretraining")
    if k == "full":
        meta["survival"] = survival(joint)
    checks = Counter()
    for b in joint:
        t = b["transfer"]
        delta = t["shared_delta"]
        if (
            "local91" in b
            or ("survival" in b) != (k == "full")
            or (k == "plain" and any(t["conditional"]))
            or not all(np.isfinite(v) for v in delta.values())
            or min(delta["base.ids.weight"], delta["base.blocks.0.qkv.weight"]) <= 0
            or len(t["conditional"]) != REPEATS
            or not np.isfinite(t["conditional"]).all()
            or not 0 <= t["opportunities"] <= min(t["eligible"], SIZE) * REPEATS
        ):
            raise ValueError("different training treatment")
        checks.update(
            draws=min(t["eligible"], SIZE) * REPEATS,
            opportunities=t["opportunities"],
        )
    meta["conditional"] = checks
    meta["transfer_by_hero"] = {h: analyze(joint, h) for h in HEROES}
    meta["exposure"] = exposure(joint, curriculum()[PRE:])
    meta["labels"] = {h: influence(joint, h) for h in HEROES}
    meta["menus"] = {h: forks(joint, h) for h in HEROES}
    return meta


def verify_training():
    train = {s for group in curriculum() for _, s, *_ in group}
    train.update(r["opening"] for r in load())
    if len(set(TEST)) != len(TEST) or len(TEST) != 1000 or set(TEST) & train:
        raise ValueError("test leakage")
    data = {k: training(k) for k in KEYS}
    if (
        len(
            {
                tuple(rec["weights"]["0"][t] for t in ("build", "combat"))
                for rec in data.values()
            }
        )
        != 1
    ):
        raise ValueError("nonidentical initialization")
    if len({data[k]["tensors"]["64"] for k in ("practice", "shared", *NEW)}) != 1:
        raise ValueError("different pretraining tensors")
    return data


def save(tag, value):
    p = ROOT / ("graph93" + ("-" + tag if tag else "") + ".json")
    p.write_text(encode(value) + "\n")
    return digest(p)


def extra(r):
    return (
        outcome(r)
        | {
            "pass1_only": int(r["act1"] and not r["act2"]),
            "high_j": int(r["complete_j"] >= 0.70),
        }
        | {
            k: float(r[k])
            for k in ("met_elite", "discard_payoff", "removals", "fights", "steps")
        }
    )


def conditional_graph(rows, panel, vocab, graph):
    """Use only the observed deck at the offer. Outcome labels never enter the policy."""
    result = {k: {} for k in panel}
    for r in rows:
        for (_, _, options, a, at), (j, pile, _, z, x, _) in zip(
            r["picks"], r["context57"], strict=True
        ):
            take = np.array([k == 17 for k, _ in options])
            if not take.any():
                continue
            if j != at:
                raise ValueError("misaligned graph rows")
            p = np.stack([project(z, x, take, scale) for scale in LEVELS])
            names = [
                vocab[i][1].removesuffix("_CARD") if k == 17 else "" for k, i in options
            ]
            for name in set(names) & result.keys():
                hit = np.array([t == name for t in names])
                idx = names.index(name)
                key = graph["targets"].get(str(options[idx][1]))
                groups = graph["sources"].get(key, [])
                best = max((sum(d in g for d in pile) for g in groups), default=0)
                if not np.isclose(best / (best + 2), x[idx][4], atol=2e-6):
                    raise ValueError("candidate support drift")
                tag = str(min(2, best)) if any(groups) else "unmapped"
                row = result[name].setdefault(tag, Counter())
                off, on, boost = p[:, hit].sum(1)
                row.update(
                    menus=1,
                    selected=int(hit[a]),
                    mass_off=float(off),
                    mass_on=float(on),
                    mass_boost=float(boost),
                )
    return result


def distribution(rs):
    """A frozen threshold audit. Pool encounters only for encounter metrics."""
    j = np.asarray([r["complete_j"] for r in rs])
    battles = Counter()
    for r in rs:
        battles.update(r["settled"])
    pooled = {}
    for loc in ("", "boss_"):
        n = battles[loc + "fights"]
        pooled[loc + "fights"] = {
            "n": n,
            "above_120": int(battles["double_cap"]) if loc else None,
            "mean": battles[loc + "full"] / n if n else None,
            "saturation": {
                k: int(battles[loc + k + "_cap"])
                for k in ("burst", "chain", "flow", "reuse")
            },
        }
    return {
        "n": len(rs),
        "quantiles": np.quantile(j, [0.5, 0.95, 0.99, 1]).tolist(),
        "high": int((j >= 0.70).sum()),
        "pooled": pooled,
    }


def graph_effects(stats):
    """Paired 2x2. Training refers only to graph visibility in stage two."""
    out = {}
    for k in ("act1", "act2", "complete_j", "won"):
        tt, tf, ft, ff = [
            np.array([r[k] for r in stats[a]])
            for a in ("practice", "practice_off", "enabled", "unplug")
        ]
        out[k] = {
            "training": paired(((tt - ft) + (tf - ff)) / 2),
            "inference": paired(((tt - tf) + (ft - ff)) / 2),
            "interaction": paired((tt - tf) - (ft - ff)),
        }
    return out


def study():
    train = verify_training()
    locks = {k: stamp(k) for k in ARMS}
    audit = ROOT / "graph93-audit.json"
    doc = json.loads(audit.read_text())
    if any(doc["parity"][k]["actor"] != s for k, s in locks.items()) or doc[
        "source"
    ] != digest(Path("g93_audit.py")):
        raise ValueError("invalid audit")
    results = {k: read(k) for k in ARMS}
    files = {k: digest(file(k)) for k in ARMS}
    save(
        "usage",
        {
            k: {"records": files[k], "heroes": {h: use(rs) for h, rs in by.items()}}
            for k, by in results.items()
        },
    )
    panel = json.loads(COMMUNITY.read_text())["community"]
    lex = json.loads(LEXICON.read_text())
    vocab = load_vocab()
    picks = {
        "source": files["full"],
        "community": digest(COMMUNITY),
        "files": files,
        "lexicon": digest(LEXICON),
    }
    exam = {k: g93_exam.read(k) for k in g93_exam.STANDARD}
    if any(len({x["menu"] for x in r}) != 1 for r in zip(*exam.values(), strict=True)):
        raise ValueError("different boss entrances")
    summary = {
        "source": digest(Path(__file__)),
        "analyses": {s: digest(Path(s)) for s in ("g92_signal.py", "g92_match.py")},
        "training": train,
        "locks": locks,
        "files": files,
        "audit": digest(audit),
    }
    for h in HEROES:
        blocks = {k: rs[h] for k, rs in results.items()}
        names = list(panel[h])
        fields = names + ["skip"]
        picks[h] = {
            "fields": fields,
            "support": conditional_graph(blocks["full"], names, vocab, lex),
            "fixed_full": measure(blocks["full"], names, vocab),
            "counts": {
                k: counts(rs, names, vocab).sum(0).astype(int).tolist()
                for k, rs in blocks.items()
            },
            "graph": {k: coverage(blocks[k], lex) for k in KEYS},
            "common_size": {
                a + "-" + b: common_size(blocks[a], blocks[b]) for a, b in PAIRS
            },
        }
        stats = {k: [extra(x) for x in rs] for k, rs in blocks.items()}
        summary[h] = {
            "graph_effects": graph_effects(stats),
            "reward": {k: distribution(rs) for k, rs in blocks.items()},
            "cells": {k: describe(rs, stats[k]) for k, rs in blocks.items()},
            "comparisons": {
                a + "-" + b: {
                    t: paired(
                        [x[t] - y[t] for x, y in zip(stats[a], stats[b], strict=True)]
                    )
                    for t in stats[a][0]
                }
                for a, b in PAIRS
            },
        }
    summary["picks"] = save("choices", picks)
    save("", summary)
    print("Verified", len(ARMS) * len(HEROES) * len(TEST), "starts")


if __name__ == "__main__":
    study()
