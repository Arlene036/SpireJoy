"""Diagnostics only. Compute menu deltas and trace access to an acquired ability."""

import argparse
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

import echo_checks
import echo_eval
import horizon_choices
import tandem_eval
from joyrm.realized import timeline
from joyrm.tandem import TandemRewardModel, components
from junction_data import write
from rise_signal import contrast
from tandem_collect import ROOT
from tandem_rewards import inputs, load
from v9_collect import ROLES
from weave_checks import context


def opportunities(g, r):
    """Trace a named diagnostic AFTER the game. Absence of evidence is not attribution."""
    if not g["won"] or not any(k == "MASTER_PLANNER" for k, _ in g["deck"]):
        return set()
    flags = {"held"}
    for b in g["bosses"].values():
        events, plays = timeline(b)
        installed = [
            i
            for i, (_, _, _, a) in events
            if a[:2] == ["power", "MasterPlanner"] and a[3] and a[2] > 0
        ]
        if not installed:
            continue
        flags.add("installed")
        seen = {}
        for i, (t, _, _, e) in events:
            if i <= installed[0] or t == 0:
                continue
            for uid in b["observed"][i][1]:
                seen.setdefault(uid, t)
            if seen:
                flags.add("granted")
            if e[0] != "draw" or e[1] not in b["observed"][i][1] or seen[e[1]] >= t:
                continue
            flags.add("later_draw")
            for j, (turn, _, _, a) in events[i + 1 :]:
                if turn != t or a[0] == "enemy":
                    break
                if a[0] == "discard" and any(
                    j == k for p in plays.values() for k, _ in p.events["discard"]
                ):
                    flags.add("discard_window")
                    if a[1] == e[1]:
                        flags.add("discarded")
                if a[0] in ("play", "burn", "discard") and a[1] == e[1]:
                    break
    if any(
        m["anchor"] == "MASTER_PLANNER"
        and m["family"] == "granted_return"
        and m["credit"]
        for m in r["matches"]
    ):
        flags.add("returned")
    if r["rejected_returns"]:
        flags.add("rejected_block")
    return flags


def changes(r):
    """Remove one term at a time and recompute the floor, without refitting."""
    if not r["reward"]:
        return [0.0] * 6
    p, c, u, s, d = (
        r["realized"],
        r["combat"],
        r["conversion"],
        r["scaling"],
        r["off_axis"],
    )

    def reward(u, s, d):
        return 0.1 + 0.9 * components(p, c, u, s, d)[0]

    return [
        r["echo_reward"],
        r["reward"],
        reward(u, 0, d),
        reward(u, s, 0),
        reward(0, s, d),
        1.0,
    ]


def train_audit():
    judge = TandemRewardModel()
    table = load()
    groups = defaultdict(list)
    totals = {role: Counter() for role in ROLES}
    stage = Counter()
    unique = defaultdict(set)
    impact = defaultdict(list)
    for split, key, i, _, g in inputs():
        r = judge.evaluate(g)
        if r["reward"] != table[split][key][i]:
            raise ValueError("in-process and isolated payments differ")
        role = key.split("-")[0]
        values = changes(r)
        if g["won"]:
            totals[role].update(
                wins=1,
                growth_paid=r["growth_bonus"] > 0,
                gap_paid=values[3] > values[1] + 1e-9,
                missing=r["off_axis"] > 0,
                overlap=r["realized"] > 0 and r["growth_bonus"] > 0,
                positive_conversion=r["conversion"] > 0,
                full_p=r["realized"] == 1,
                observed_only=not r["conversion"] and r["realized"] > 0,
            )
            impact[role].append(r["conversion"])
        if split != "natural":
            groups[split, key].append(values)
        if role == "Silent":
            for name in sorted(opportunities(g, r)):
                stage[name] += 1
                unique[name].add(key)
    orders = {}
    terms = {}
    for role in ROLES:
        c = {n: Counter() for n in ("judge", "growth", "gap", "conversion", "binary")}
        for (_, k), v in groups.items():
            if k.startswith(role + "-"):
                x = np.array(v).reshape(-1, 4, 6)
                for name, col in zip(c, (0, 2, 3, 4, 5), strict=True):
                    c[name].update(contrast(x[:, :, col], x[:, :, 1]))
        if c["judge"]["menus"] != 80:
            raise ValueError("missing training menus")
        orders[role] = c.pop("judge")
        terms[role] = {
            "counts": totals[role],
            "conversion_mean": mean(impact[role]),
            **c,
        }
    write(ROOT / "terms.json", terms)
    out = {"orders": orders, "planner": {k: [stage[k], len(unique[k])] for k in stage}}
    write(ROOT / "signals.json", out)
    print(out)


def weights(label):
    if label in ("parent", "instinct"):
        return echo_checks.weights(label)
    if label == "echo":
        return echo_eval.actors(label)
    return tandem_eval.actors("tandem" if label == "rules" else label)


def menu_audit():
    names = {
        "rules": "Tandem",
        "binary": "纯胜负",
        "echo": "Echo",
        "instinct": "原版 Instinct",
        "parent": "前期纯胜率策略",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in names}, labels=names
    )
    write(
        ROOT / "context.json",
        {k: context(k, get_weights=weights) for k in ("rules", "binary", "echo")},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["train", "menus"])
    if cli.parse_args().mode == "menus":
        menu_audit()
    else:
        train_audit()
