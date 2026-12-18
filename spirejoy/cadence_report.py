"""Aggregate two disjoint panels. Keep all episode traces in the private viewer."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import braid_report
import cadence_eval
import cadence_rewards as rm
import cohort_fit
import cohort_report
import mesh_observe
import wake_report
from cadence_rewards import ROOT
from effect_rules import load_vocab
from joyrm.cadence import CadenceRewardModel
from junction_data import write
from mesh_audit import permuted
from mesh_loop import inspect, summarize
from pulse_reward import Pulse
from rise_report import paired
from v2_blind import name
from v9_collect import ROLES, digest, read

OUT = Path("results/cadence.json")
LABELS = ("binary", "cadence")


def source(tag):
    return json.loads((ROOT / (tag + ".json")).read_text())


def translated(loops):
    for loop in loops:
        for zone in loop["last"]["cards"]:
            for item in zone:
                item[1] = name(item[1]) if item[1] else "未确认"
        loop["burn_cards"] = [[name(k), n] for k, n in loop["burn_cards"].most_common()]
        for item in loop["draws"] + loop["returns"] + loop["conversion"]["paid"]:
            item["card"] = name(item["card"])
    return loops


def details(g, r, high, v):
    view = cohort_report.details(g, r, high, v)
    if not g["won"]:
        return view
    mult = 1 - 0.15 * r["continuity"] - 0.80 * r["flow_score"]
    for field in ("cost", "growth"):
        view[field] *= mult
    # Ordered waterfall. Each term is included once in J, before the terminal square.
    base = 0.35 * r["realized"] + 0.30 * r["combat"] + 0.35 * r["conversion"]
    view["parts"] = [
        0.35 * r["realized"],
        0.30 * r["combat"],
        0.35 * r["conversion"],
        (1 - base) * 0.25 * r["recurrence"],
        r["growth_bonus"],
        -r["gap_cost"],
        0.15 * (1 - r["cohort_joy"]) * r["continuity"],
        0.80 * (1 - r["cohort_joy"]) * r["flow_score"],
    ]
    if abs(sum(view["parts"]) - view["J"]) > 1e-8:
        raise ValueError("score did not reconcile")
    view.update(
        X=r["continuity"],
        F=r["friction"],
        B=r["cohort_joy"],
        Y=r["flow_score"],
        D=r["off_axis"],
        prior=r["mesh_joy"],
        rhythm=[
            {
                "redraw": f["redraw"],
                "relay": f["relay"],
                "rapid": [
                    [
                        a["turn"],
                        name(a["key"]),
                        a["uid"],
                        a["first"],
                        a["draw"],
                        a["play"],
                    ]
                    for a in f["rapid"]
                ],
            }
            for f in r["rhythm"]
        ],
        pairs=[
            [name(a), name(b), *item["shares"]]
            for item in r["shared_pairs"]
            for a, b in [item["pair"]]
        ],
    )
    for key in ("missed", "sheltered"):
        view[key] = [
            [name(a["key"]), a["misses"], a["chances"], a["weight"]] for a in r[key]
        ]
    return view


def report(rows, keys):
    out = wake_report.report(rows, keys)
    wins = [x for x in rows if x["wins"]]
    out["mean_win"].update(
        {
            k: mean(x[k] for x in wins)
            for k in ("X", "null", "F", "B", "Y", "redraw", "relay", "prior", "lift")
        }
    )
    out["counts"].update(
        {
            k: sum(x[k] for x in wins)
            for k in (
                "same",
                "sheltered",
                "miss",
                "both_growth",
                "late_play",
                "has_redraw",
                "has_relay",
                "sustained",
                "flow_high",
            )
        }
    )
    return out


def measure(panel, label, ref, judge, v):
    folder = cadence_eval.check(panel, label)
    raw, stats, views = {}, {}, {}
    for h in ROLES:
        p = Pulse(h)
        rows = []
        loops = []
        cards = {k: [0] * 4 for k in ref[h]["community"]}
        for s in cadence_eval.PANELS[panel]:
            (g,) = read(folder / f"{h}-{s}.gz")
            loop = []
            if g["won"]:
                loop = [inspect(b) for b in g["bosses"].values()]
                loops.append(loop)
            g = mesh_observe.strip(g)
            r = judge.evaluate(g)
            row = wake_report.trace(g, judge, p, v)
            view = details(g, r, bool(row["high"]), v)
            if g["won"]:
                view["loops"] = translated(loop)
                for k, vals in braid_report.acquisition(g, r, cards).items():
                    cards[k] = [a + b for a, b in zip(cards[k], vals, strict=True)]
                row.update(
                    X=r["continuity"],
                    F=r["friction"],
                    B=r["cohort_joy"],
                    prior=r["mesh_joy"],
                    Y=r["flow_score"],
                    lift=view["parts"][-1],
                    redraw=mean(f["redraw"]["score"] for f in r["rhythm"]),
                    relay=mean(f["relay"]["score"] for f in r["rhythm"]),
                    has_redraw=any(f["redraw"]["score"] for f in r["rhythm"]),
                    has_relay=any(f["relay"]["score"] for f in r["rhythm"]),
                    sustained=any(
                        f[k].get("sustained", False)
                        for f in r["rhythm"]
                        for k in ("redraw", "relay")
                    ),
                    flow_high=r["flow_score"] > 0 and row["high"],
                    null=permuted(r["channels"], s),
                    same=bool(r["shared_pairs"]),
                    miss=bool(r["missed"]),
                    sheltered=bool(r["sheltered"]),
                    both_growth=all(f["hits"] for f in r["growth_flow"]),
                    late_play=any(x[-1] for l in view["later"] for x in l),
                    cost=view["cost"],
                    bonus=view["growth"],
                )
                row["return_bonus"] *= (
                    1 - 0.15 * r["continuity"] - 0.80 * r["flow_score"]
                )
            rows.append(row)
            views[h, s] = view
        raw[h] = rows
        stats[h] = report(rows, cards)
        stats[h]["held_played_both_core"] = cards
        stats[h]["loops"] = {
            "combined": summarize([x for ls in loops for x in ls]),
            "last": summarize([ls[-1] for ls in loops]),
            "first": summarize([ls[0] for ls in loops]),
            "small_wins": sum(any(x["at_eight"] for x in ls) for ls in loops),
            "cycle_wins": sum(any(x["cycle"] for x in ls) for ls in loops),
        }
    stats["overall"] = report([r for h in ROLES for r in raw[h]], [])
    return stats, raw, views


def panel_report(panel, ref, judge, v):
    stats, rows, views = {}, {}, {}
    for k in LABELS:
        stats[k], rows[k], views[k] = measure(panel, k, ref, judge, v)
        x = stats[k]["overall"]
        print(panel, k, x["wins"], x["high"], flush=True)
    common = {}
    screens = []
    for h in ROLES:
        c = Counter()
        for i, s in enumerate(cadence_eval.PANELS[panel]):
            screens.append(
                {
                    "hero": h,
                    "seed": str(s),
                    "results": {k: views[k][h, s] for k in LABELS},
                }
            )
            a, b = [rows[k][h][i] for k in LABELS]
            if a["wins"] and b["wins"]:
                c.update(
                    both=1,
                    high_a=a["high"],
                    high_b=b["high"],
                    more_Y=int(b["Y"] > a["Y"]),
                    less_Y=int(b["Y"] < a["Y"]),
                    more_X=int(b["X"] > a["X"]),
                    less_X=int(b["X"] < a["X"]),
                    less_idle=int(b["F"] < a["F"]),
                    more_idle=int(b["F"] > a["F"]),
                )
        common[h] = c
    return {
        "first": cadence_eval.PANELS[panel].start,
        "count": len(cadence_eval.PANELS[panel]),
        "stats": stats,
        "both": common,
        "paired": paired({"binary": rows["binary"], "rise": rows["cadence"]}),
    }, screens


def main():
    rm.load()
    judge = CadenceRewardModel()
    v = load_vocab()
    ref = json.loads(cohort_report.OUT.read_text())["baseline"]
    models = {
        "binary": cohort_fit.validate("binary"),
        "cadence": source("cadence/summary"),
    }
    results = {
        "baseline": ref,
        "judge": digest(rm.PACKAGE),
        "observer": digest(mesh_observe.OBSERVER),
        "actors": {k: t["actors"] for k, t in models.items()},
        "updates": {
            k: {field: t[field] for field in ("delta", "path", "solve")}
            for k, t in models.items()
        },
        "signal": models["cadence"]["signal"],
        "sources": {
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("cadence_*.py")),
                Path("joyrm/cadence.py"),
                Path("cadence_review.html"),
            ]
        },
    }
    for k in ("probe", "context", "held", "choices", "credit", "coverage"):
        results["menus" if k == "choices" else k] = source(k)
    for k in ("signals", "counts"):
        results[k] = source("payments")[k]
    for a, b in [("binary", "binary"), ("rules", "cadence")]:
        if {
            results["menus"]["weights"][a],
            results["probe"]["actors"][a],
            results["context"][a]["context"]["actor"],
        } != {models[b]["actors"][-1]}:
            raise ValueError("different actor in menus")
    if results["credit"]["overall"]["wins"] != sum(
        c["wins"] for c in results["counts"].values()
    ):
        raise ValueError("wrong credit sample")
    for h in ROLES:
        if results["coverage"][h]["fights"] != 2 * results["counts"][h]["wins"]:
            raise ValueError("mismatched coverage panel")
        for term, axis in [("Y", "no_flow"), ("X", "no_overlap")]:
            if (
                results["credit"][h][term]["labels_flipped"]
                != results["signals"][h][axis]["label_flips"]
            ):
                raise ValueError("label sensitivity changed")
    data = {"examples": examples(judge, v)}
    for panel, key in (("dev", "games"), ("fresh", "fresh")):
        results[panel], data[key] = panel_report(panel, ref, judge, v)
    render(data)
    write(OUT, results)


def examples(judge, v):
    examples = {}
    for tag in rm.CASES:
        g = source(tag)
        r = judge.evaluate(g)
        if json.loads(json.dumps(r)) != source(tag + "-receipt"):
            raise ValueError("example mismatch")
        examples[tag] = details(g, r, None, v)
    loop = json.loads(Path("runs/mesh/loop.json").read_text())
    if loop:
        g = mesh_observe.strip(loop)
        r = judge.evaluate(g)
        view = details(g, r, None, v)
        view["loops"] = translated([inspect(b) for b in loop["bosses"].values()])
        if not any(f["cycle"] for f in view["loops"]):
            raise ValueError("missing cycle in selected example")
        examples["loop"] = view
    return examples


def render(data):
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path("cadence_review.html").read_text()
    (ROOT / "review.html").write_text(template.replace("__DATA__", payload))
    examples_only = json.dumps(
        {"examples": data["examples"]},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = template.replace('<a href="choices.html">抓牌局面对照 ↗</a>', "")
    (ROOT / "rewards.html").write_text(template.replace("__DATA__", examples_only))


if __name__ == "__main__":
    main()
