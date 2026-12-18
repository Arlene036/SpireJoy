"""Compare three actors with the same frozen benchmark and the same new rules."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import braid_report
import joy13_eval as trial
import joy13_rewards as rm
import mesh_observe
from cadence_report import OUT as CONTROL
from effect_rules import load_vocab
from joy13_rewards import ROOT
from joyrm.joy13 import Joy13RewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect, summarize
from pulse_reward import Pulse
from rise_report import observe, paired
from v9_collect import ROLES, digest, read

OUT = Path("results/joy13.json")
LABELS = ("binary", "cadence", "joy13")


def source(tag):
    return json.loads((ROOT / (tag + ".json")).read_text())


def details(g, r, high, v):
    base = braid_report.describe(g, r, high, v)
    view = {k: base[k] for k in ("won", "floor", "cards", "reward", "high", "picks")}
    if g["won"]:
        view.update(
            q=r["rule13"], previous=r["previous_reward"], fights=r["mechanisms"]
        )
    return view


def report(rows, keys):
    wins = [r for r in rows if r["wins"]]
    return {
        "starts": len(rows),
        "wins": len(wins),
        "high": sum(r["high"] for r in wins),
        "reward": mean(r["reward"] for r in rows),
        "mean_win": {
            k: mean(r[k] for r in wins)
            for k in (
                "size",
                "J",
                "P",
                "closing_gain",
                "F",
                *rm.TERMS,
                *rm.CASES,
                "general",
                "bonus",
                "coverage",
                "assigned",
            )
        },
        "counts": {
            k: sum(r[k] for r in wins)
            for k in (
                "active",
                "draws",
                "repeated",
                "self_high",
                "capped",
                "auto_play",
                "paid_auto",
                "strength_observed",
                "burned",
                "rapid",
                "any_reuse",
                "both_mechanism",
                "damage",
                "attributed",
            )
        },
        "leading": Counter(r["leading"] for r in wins),
        "skips": [sum(r[k] for r in rows) for k in ("skips", "menus")],
        "picks": {
            key: [sum(r[k][key] for r in rows) for k in ("taken", "offered")]
            for key in keys
        },
    }


def measure(panel, label, ref, judge, v):
    folder = trial.check(panel, label)
    raw, stats, views = {}, {}, {}
    for h in ROLES:
        p = Pulse(h)
        rows = []
        loops = []
        cards = {k: [0] * 4 for k in ref[h]["community"]}
        for s in trial.PANELS[panel]:
            (g,) = read(folder / f"{h}-{s}.gz")
            r = judge.evaluate(g)

            class Receipt:
                def evaluate(self, game, receipt=r):
                    return receipt

            row = observe(thin(mesh_observe.strip(g)), Receipt(), p, v)
            if g["won"]:
                loops.append([inspect(b) for b in g["bosses"].values()])
                for k, vals in braid_report.acquisition(g, r, cards).items():
                    cards[k] = [a + b for a, b in zip(cards[k], vals, strict=True)]
                q = r["rule13"]
                fs = r["mechanisms"]
                row.update(
                    **{k: q[k] for k in ("P", "general", "bonus", *rm.TERMS)},
                    **q["styles"],
                    F=r["friction"],
                    capped=int(q["joy"] == 1),
                    leading=max(q["styles"], key=q["styles"].get)
                    if q["bonus"]
                    else "none",
                    coverage=mean(f["attributed"] / f["damage"] for f in fs),
                    assigned=mean(sum(f["mass"].values()) for f in fs),
                    damage=sum(f["damage"] for f in fs),
                    attributed=sum(f["attributed"] for f in fs),
                    auto_play=sum(
                        f["sly"]["native"] + f["sly"]["acquired"] for f in fs
                    ),
                    paid_auto=sum(f["sly"]["paid"] for f in fs),
                    strength_observed=sum(f["strength_uplift"] > 0 for f in fs),
                    burned=sum(f["active"] for f in fs),
                    rapid=sum(f["replayed_after"] for f in fs),
                    any_reuse=int(q["reuse"] > 0),
                    both_mechanism=int(q["realization"] > 0),
                )
            rows.append(row)
            views[h, s] = details(g, r, bool(row["high"]), v)
        raw[h] = rows
        stats[h] = report(rows, cards)
        stats[h]["held_played_both_core"] = cards
        stats[h]["loops"] = {
            "combined": summarize([x for ls in loops for x in ls]),
            "first": summarize([ls[0] for ls in loops]),
            "last": summarize([ls[-1] for ls in loops]),
            "small_wins": sum(any(x["at_eight"] for x in ls) for ls in loops),
            "cycle_wins": sum(any(x["cycle"] for x in ls) for ls in loops),
        }
    stats["overall"] = report([row for h in ROLES for row in raw[h]], [])
    return stats, raw, views


def panel_report(panel, old, judge, v):
    stats, rows, views = {}, {}, {}
    for k in LABELS:
        stats[k], rows[k], views[k] = measure(panel, k, old["baseline"], judge, v)
        x = stats[k]["overall"]
        print(panel, k, x["wins"], x["high"], flush=True)
        if k != "joy13":
            for h in ROLES:
                previous = old[panel]["stats"][k][h]
                for key in (
                    "starts",
                    "wins",
                    "high",
                    "picks",
                    "skips",
                    "held_played_both_core",
                ):
                    if stats[k][h][key] != previous[key]:
                        raise ValueError((panel, k, h, key))
    both = {}
    for k in LABELS[:-1]:
        same = [
            (a, b)
            for h in ROLES
            for a, b in zip(rows[k][h], rows["joy13"][h], strict=True)
            if a["wins"] and b["wins"]
        ]
        both[k] = {
            "wins": len(same),
            **{
                t: mean(b[t] - a[t] for a, b in same)
                for t in ("J", "P", "high", "size", "F", *rm.TERMS)
            },
        }
    return {
        "first": trial.PANELS[panel].start,
        "count": len(trial.PANELS[panel]),
        "stats": stats,
        "both": both,
        "paired": {
            k: paired({"binary": rows[k], "rise": rows["joy13"]}) for k in LABELS[:-1]
        },
    }, [
        {"hero": h, "opening": s, "results": {k: views[k][h, s] for k in LABELS}}
        for h in ROLES
        for s in trial.PANELS[panel]
    ]


def examples(judge, v):
    result = {}
    for tag in ("loop", *rm.CASES):
        g = (
            source(tag)
            if tag != "loop"
            else json.loads(Path("runs/mesh/loop.json").read_text())
        )
        r = judge.evaluate(g)
        if tag != "loop" and json.loads(json.dumps(r)) != source(tag + "-receipt"):
            raise ValueError("example mismatch")
        result[tag] = details(g, r, None, v)
    return result


def render(data):
    html = Path("joy13_review.html").read_text()
    assert html.count("__DATA__") == 1
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    (ROOT / "rewards.html").write_text(
        html.replace("__DATA__", blob.replace("<", r"\u003c"))
    )


def main():
    rm.load()
    judge = Joy13RewardModel()
    v = load_vocab()
    old = json.loads(CONTROL.read_text())
    summary = source("joy13/summary")
    results = {
        "baseline": old["baseline"],
        "judge": digest(rm.PACKAGE),
        "observer": digest(mesh_observe.OBSERVER),
        "actors": {k: list(map(digest, trial.actors(k))) for k in LABELS},
        "updates": {k: summary[k] for k in ("delta", "path", "solve", "signal")},
        "sources": {
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("joy13_*.py")),
                Path("joyrm/joy13.py"),
                Path("joy13_review.html"),
            ]
        },
    }
    for k in ("probe", "context", "held", "choices", "support"):
        results["menus" if k == "choices" else k] = source(k)
    for k in ("signals", "counts"):
        results[k] = source("payments")[k]
    if results["support"]["reachable"] != results["counts"]["Silent"]["auto"]:
        raise ValueError("unmatched support panel")
    for a, b in (("rules", "joy13"), ("cadence", "cadence"), ("binary", "binary")):
        actor = results["actors"][b][-1]
        if (
            results["menus"]["weights"][a] != actor
            or results["context"][a]["context"]["actor"] != actor
            or (a != "cadence" and results["probe"]["actors"][a] != actor)
        ):
            raise ValueError("unmatched draft head")
    data = {"examples": examples(judge, v)}
    for panel in trial.PANELS:
        results[panel], data[panel] = panel_report(panel, old, judge, v)
    render(data)
    write(OUT, results)


if __name__ == "__main__":
    main()
