"""Separate reward diagnostics from training. Never feed the proxy back into payments."""

import argparse
from collections import Counter, defaultdict

import numpy as np

import horizon_choices
import tandem_alignment
import tandem_hold
import tandem_probe
from ember_eval import actors
from ember_rewards import ROOT, inputs, load
from joyrm.ember import EmberRewardModel, components
from junction_data import write
from pulse_reward import Pulse
from rise_signal import contrast
from tandem_checks import opportunities
from tandem_checks import weights as legacy
from v9_collect import ROLES
from weave_checks import context

VARIANTS = ("binary", "tandem", "ember", "no_growth", "no_returns", "no_gap", "linear")


def scores(r):
    if not r["reward"]:
        return dict.fromkeys(VARIANTS, 0.0)
    p, c, u, s, e, d = (
        r[k]
        for k in (
            "realized",
            "combat",
            "conversion",
            "scaling",
            "recurrence",
            "off_axis",
        )
    )

    def pay(s, e, d):
        return 0.1 + 0.9 * components(p, c, u, s, e, d)[0] ** 2

    return {
        "binary": 1.0,
        "tandem": r["tandem_reward"],
        "ember": r["reward"],
        "no_growth": pay(0, e, d),
        "no_returns": pay(s, 0, d),
        "no_gap": pay(s, e, 0),
        "linear": 0.1 + 0.9 * r["joy"],
    }


def train_audit():
    judge = EmberRewardModel()
    table = load()
    groups = defaultdict(list)
    totals = defaultdict(Counter)
    planner = defaultdict(set)
    stages = Counter()
    for split, k, i, old, g in inputs():
        hero = k.split("-")[0]
        r = judge.evaluate(g)
        values = scores(r)
        if values["ember"] != table[split][k][i] or values["tandem"] != old:
            raise ValueError("payment mismatch")
        if g["won"]:
            c = totals[hero]
            c.update(x["decision"] for x in r["audit"] if len(x["draws"]) >= 2)
            c.update(
                former_flags=sum(
                    len(x["draws"]) >= 2 for x in r["audit"] if r["tandem_cost"]
                )
            )
            c.update(
                "old_" + x["decision"]
                for x in r["audit"]
                if len(x["draws"]) >= 2 and r["tandem_cost"]
            )
            for f in r["evidence"]:
                for v in f["returns"]:
                    c["repeat_hits"] += 1
                    c["extra_draw" if v["drawer"] is not None else "burn_only"] += 1
                    c["late_repeat_hits"] += int(v["turn"] > 6)
            if hero == "Silent":
                for label in sorted(opportunities(g, r)):
                    planner[label].add(k)
                    stages[label] += 1
        if split != "natural":
            groups[split, k].append([values[t] for t in VARIANTS])
    terms = {}
    for hero in ROLES:
        stats = defaultdict(Counter)
        for (_, k), v in groups.items():
            if not k.startswith(hero + "-"):
                continue
            x = np.asarray(v).reshape(-1, 4, len(VARIANTS))
            for j, t in enumerate(VARIANTS):
                if t != "ember":
                    stats[t].update(
                        contrast(x[:, :, j], x[:, :, VARIANTS.index("ember")])
                    )
        if stats["binary"]["menus"] != 80:
            raise ValueError("incomplete fork audit")
        terms[hero] = stats
    out = {
        "audit": totals,
        "planner": {s: [stages[s], len(planner[s])] for s in stages},
        "terms": terms,
    }
    write(ROOT / "signals.json", out)
    print(dict(totals), out["planner"])


def check_panel():
    judge = EmberRewardModel()
    old = tandem_hold.panel()
    pulse = {h: Pulse(h) for h in ROLES}
    rows = defaultdict(list)
    payments = defaultdict(list)
    for k, g in tandem_alignment.held():
        r = judge.evaluate(g)
        hero = k[0].split("-")[0]
        if old[k][len(rows[k])] != [
            int(g["won"]),
            r.get("tandem_reward", 0),
            r.get("echo_reward", 0),
        ]:
            raise ValueError("holdout mismatch")
        q = pulse[hero]
        rows[k].append(
            {
                "win": g["won"],
                "high": g["won"] and q.target(g) >= q.reference["cut"],
                **scores(r),
            }
        )
        payments[k].append([int(g["won"]), r["reward"], r.get("tandem_reward", 0)])
    if {k: len(v) for k, v in rows.items()} != {k: len(v) for k, v in old.items()}:
        raise ValueError("incomplete held panel")
    result = {
        h: tandem_alignment.describe(
            {
                k: v
                for k, v in rows.items()
                if h == "overall" or k[0].startswith(h + "-")
            },
            VARIANTS,
            "ember",
        )
        for h in (*ROLES, "overall")
    }
    write(ROOT / "alignment.json", result)
    print(result["overall"], flush=True)
    return payments


def weights(tag):
    return actors("ember") if tag == "rules" else legacy(tag)


def menus():
    names = {
        "rules": "Ember",
        "binary": "纯胜负",
        "tandem": "Tandem",
        "instinct": "原版 Instinct",
        "parent": "前期纯胜率策略",
    }
    horizon_choices.generate(
        root=ROOT, policies=lambda: {k: weights(k)[-1] for k in names}, labels=names
    )
    write(
        ROOT / "context.json",
        {k: context(k, get_weights=weights) for k in ("rules", "binary", "tandem")},
    )
    tandem_probe.main(ROOT, weights)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["train", "hold", "menus"])
    mode = cli.parse_args().mode
    if mode == "train":
        train_audit()
    elif mode == "hold":
        panel = check_panel()
        tandem_hold.evaluate(
            panel,
            {k: actors(k)[-1] for k in ("binary", "tandem", "ember")},
            ROOT,
            "ember",
            "tandem",
        )
    else:
        menus()
