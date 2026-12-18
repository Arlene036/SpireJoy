"""Audits only. No card-specific observation enters the training program."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

import canopy_trial
import echo_eval
import horizon_choices
import rise_eval
from echo_observe import ROOT
from echo_rewards import inputs, load
from joyrm.echo import EchoRewardModel
from junction_data import write
from rise_signal import contrast
from v9_collect import ROLES
from weave_checks import context


def train_audit():
    judge = EchoRewardModel()
    table = load()
    groups = defaultdict(list)
    totals = {role: Counter() for role in ROLES}
    stage = Counter()
    unique = defaultdict(set)
    for split, key, i, old, g in inputs():
        r = judge.evaluate(g)
        if r["reward"] != table[split][key][i]:
            raise ValueError("in-process and isolated payments differ")
        role = key.split("-")[0]
        new = r["reward"]
        bonus, cost = r.get("growth_bonus", 0), r.get("gap_cost", 0)
        if g["won"]:
            totals[role].update(
                wins=1,
                growth_paid=bonus > 0,
                both_capped=r["scaling"] == 1,
                gap_paid=cost > 0,
                missing=r["off_axis"] > 0,
                overlapping=bonus > 0 and r["credited"] == "delayed_growth",
            )
        if split != "natural":
            groups[key].append([old, new, new - 0.9 * bonus, new + 0.9 * cost])
        if not g["won"] or not key.startswith("Silent-"):
            continue
        # Read only after terminal payments are sealed. Count trajectories and
        # distinct starting seeds separately to expose repeated forks.
        held = any(k == "MASTER_PLANNER" for k, _ in g["deck"])
        if not held:
            continue
        fights = list(g["bosses"].values())
        marks = [
            m
            for m in r["matches"]
            if m["family"] == "granted_return" and m["anchor"] == "MASTER_PLANNER"
        ]
        facts = {
            "held": True,
            "installed": any(
                e[:2] == ["power", "MasterPlanner"] and e[3] and e[2] > 0
                for b in fights
                for _, (_, _, _, e) in b["events"]
            ),
            "granted": any(ids for b in fights for _, ids in b["observed"]),
            "returned": bool(marks),
            "improved": bool(marks and r["reward"] > old),
        }
        for name, yes in facts.items():
            if yes:
                stage[name] += 1
                unique[name].add(key)
    contrasts = {}
    terms = {}
    for role in ROLES:
        c, growth, gap = Counter(), Counter(), Counter()
        for k, v in groups.items():
            if k.startswith(role + "-"):
                x = np.array(v).reshape(-1, 4, 4)
                c.update(contrast(x[:, :, 0], x[:, :, 1]))
                growth.update(contrast(x[:, :, 2], x[:, :, 1]))
                gap.update(contrast(x[:, :, 3], x[:, :, 1]))
        if c["menus"] != 72:
            raise ValueError("missing training menus")
        contrasts[role] = c
        terms[role] = {"counts": totals[role], "growth": growth, "gap": gap}
    write(ROOT / "terms.json", terms)
    out = {
        "orders": contrasts,
        "planner": {k: [stage[k], len(unique[k])] for k in stage},
    }
    write(ROOT / "signals.json", out)
    print(out)


def weights(label):
    if label == "parent":
        return horizon_choices.actor_files(horizon_choices.ALT)
    if label == "rise":
        return rise_eval.actors(label)
    if label == "instinct":
        return canopy_trial.weights(label)
    return echo_eval.actors("echo" if label == "rules" else label)


def menu_audit():
    names = {
        "rules": "Echo",
        "binary": "纯胜负",
        "rise": "Rise",
        "instinct": "原版 Instinct",
        "parent": "前期纯胜率策略",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in names}, labels=names
    )
    result = {k: context(k, get_weights=weights) for k in ("rules", "binary", "rise")}
    if json.loads(json.dumps(result["binary"], allow_nan=False)) != json.loads(
        (canopy_trial.ROOT / "context-binary.json").read_text()
    ):
        raise ValueError("context control drift")
    write(ROOT / "context.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["train", "menus"])
    if cli.parse_args().mode == "menus":
        menu_audit()
    else:
        train_audit()
