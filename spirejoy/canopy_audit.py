"""Only descriptive probes. This module and its card list are never used to fit an actor."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import canopy_collect as exp
import canopy_data as data
import canopy_trial as trial
import chord_coverage
import junction_collect as first
import recur_audit
from effect_rules import load_vocab
from joyrm import guard, revisit
from joyrm.realized import INSTALL, timeline
from joyrm.reuse import ReuseRewardModel
from recur_common import matched_summary
from v9_collect import ROLES, digest, read


def observe(start, values, role, logs):
    games = list(logs)
    recur_audit.observe(start, values, role, iter(games))
    model = ReuseRewardModel()
    values["protection"] = guard.summary(
        (g, model.evaluate(g)) for g in games if g["won"]
    )


def common():
    folders = [trial.verify(label)[0] for label in ("binary", "canopy")]
    model = ReuseRewardModel()

    def one(folder, r, i):
        (g,) = read(folder / f"{r}-{i}.gz")
        return {**model.evaluate(g), "won": g["won"], "size": len(g["deck"])}

    out = {}
    for r in ROLES:
        stats = matched_summary([one(f, r, i) for f in folders] for i in trial.DEV)
        high = stats["high_by_family"]
        high["canopy"] = high.pop("recur")
        stats["changes"]["canopy_high_exclusive"] = stats["changes"].pop(
            "recur_high_exclusive", 0
        )
        out[r] = stats
    return out


def covers():
    old, new = exp.choose(list(exp.scan()), first.validate())
    expected = json.loads(exp.PLAN.read_text())["chosen"]
    if new != expected:
        raise ValueError("different selected menus")

    def cells(role, group):
        return Counter(c for r in group if r["role"] == role for c in r["cells"])

    return {
        r: {
            "previous": cells(r, old),
            "new": cells(r, new),
            "combined": cells(r, old + new),
        }
        for r in ROLES
    }


def opportunities(plays, key, sheet):
    """Locate which gates break after a recorded installation. Diagnostic only."""
    out = set()
    rows = [m for m in sheet["matches"] if m["anchor"] == key and m["potential"] > 0]
    for m in rows:
        f = m["family"]
        if f not in INSTALL:
            continue
        out.add("complete")
        cores = [
            v
            for v in plays.values()
            if v.key == key
            and not v.generated
            and any(
                e[1] in INSTALL[f] and e[2] > 0 and e[3] for _, e in v.events["power"]
            )
        ]
        if not cores:
            continue
        out.add("installed")
        after = [
            p
            for p in plays.values()
            if p.i > min(c.end for c in cores) and not p.generated and p.key != key
        ]
        if f not in ("draw_trigger", "skill_reuse"):
            continue
        profile = sheet["profiles"][f]
        if profile["anchor"] != key:
            continue
        partners = profile["partners"]
        draws = {p.turn for p in after if p.drawn() and p.key in partners["draw"]}
        if draws:
            out.add("later_draw")
        if f == "skill_reuse":
            providers = {p.i for p in after if p.key in partners["discard"]}
            gains = {
                p.turn for p in after if p.seen("gain") and p.key in partners["energy"]
            }
            for q in after:
                if (
                    q.source not in providers
                    or q.key not in partners["skill"]
                    or not q.outcome()
                ):
                    continue
                out.add("skill_return")
                if q.turn in draws:
                    out.add("return_with_draw")
                    if q.turn in gains:
                        out.add("return_with_draw_gain")
    return out


def marker(g, receipt, key):
    retained = any(entry[0] == key for entry in g["deck"])
    used = False
    stages = set()
    for b in g["bosses"].values():
        _, plays = timeline(b)
        stages.update(opportunities(plays, key, receipt))
        used |= any(p.key == key and not p.generated for p in plays.values())
    earned = any(m["anchor"] == key and m["credit"] > 0 for m in receipt["matches"])
    partner = any(
        p["partner"] == key
        for m in receipt["matches"]
        if m["credit"]
        for f in m["proofs"]
        for p in f
    )
    returns = [x for x in revisit.audit(g, receipt) if x["anchor"] == key]
    if returns:
        stages.add("delayed")
        if not earned:
            stages.add("delayed_no_credit")
    return Counter(stages) + Counter(
        wins=1,
        retained=int(retained),
        used=int(used),
        core=int(earned),
        paired=int(earned or partner),
    )


def rank_agreement(table):
    """Use all pairs. Split the strict comparisons from the tie rate."""
    counts = Counter()
    for i, j in combinations(range(4), 2):
        a, b = table[i], table[j]
        counts["pairs"] += 1
        if a[0] == b[0]:
            counts["equal_training"] += 1
        elif a[1] == b[1]:
            counts["equal_check"] += 1
        else:
            counts["comparable"] += 1
            counts["correct"] += (a[0] > b[0]) == (a[1] > b[1])
    return counts


def branches():
    judge = ReuseRewardModel()
    roles = chord_coverage.exposure()
    vocab = load_vocab()
    cards = {r: {name: Counter() for name in rec["counts"]} for r, rec in roles.items()}
    groups = {"train": Counter(), "held": Counter()}
    counts = Counter()
    held_pairs = []
    for m, h in zip(data.load(), data.load(True), strict=True):
        key = m["key"]
        role = key.split("-")[0]
        file = exp.OUT / (key + ".gz")
        if (
            m["key"] != h["key"]
            or digest(file) != h["games"]
            or m["games"] != h["games"]
        ):
            raise ValueError("changed episodes")
        original, *games = read(file)
        ((_, _, options, _, _),) = [p for p in original["picks"] if p[-1] == m["idx"]]
        names = [vocab[x][1] if t == 17 else None for t, x in options]
        for name in {s.removesuffix("_CARD") for s in names if s}:
            if name in cards[role]:
                cards[role][name]["offers"] += 1
        count = 0
        held = []
        summed = [0.0] * 4
        for i, (g, (w, r)) in enumerate(
            zip(games, m["payoffs"] + h["payoffs"], strict=True)
        ):
            oid = i % 4
            if g["fork"] != [m["idx"], m["act"], i // 4, oid, 4] or g["won"] != w:
                raise ValueError("broken branch")
            sheet = judge.evaluate(g)
            if r != sheet["reward"]:
                raise ValueError("changed evaluator")
            reserve = i >= len(m["payoffs"])
            if reserve:
                held_pairs.append((g, sheet))
                count += w
                held.append(r)
            else:
                summed[oid] += r
            group = groups["held" if reserve else "train"]
            group["episodes"] += 1
            group["won"] += w
            if w:
                group["marked"] += sheet["joy"] >= 0.70
                group["paid"] += sheet["realized"] > 0
            name = names[oid]
            if name and name.removesuffix("_CARD") in cards[role]:
                row = cards[role][name.removesuffix("_CARD")]
                row["tries"] += 1
                row["held"] += reserve
                if w:
                    row.update(marker(g, sheet, name))
        counts["menus"] += 1
        counts["multiple_wins"] += count >= 2
        counts["four_wins"] += count == 4
        counts.update(rank_agreement(list(zip(summed, held, strict=True))))
    if (counts["menus"], groups["train"]["episodes"], groups["held"]["episodes"]) != (
        72,
        864,
        288,
    ):
        raise ValueError("incomplete trial")
    return {
        "roles": roles,
        "offers": cards,
        "cells": covers(),
        "counts": counts,
        "partitions": groups,
        "protection": guard.summary(held_pairs),
        "held_sha256": digest(data.HOLD),
        "source": digest(Path(__file__)),
        "delayed_probe": digest(Path(revisit.__file__)),
    }


if __name__ == "__main__":
    result = branches()
    (exp.ROOT / "check.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    print(result["counts"], result["partitions"], result["protection"])
