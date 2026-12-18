"""Compare three actors with the same frozen benchmark and the same new rules."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

import braid_report
import joy14_eval as trial
import joy14_rewards as rm
import mesh_observe
from effect_rules import load_vocab
from joy13_report import OUT as CONTROL
from joy14_rewards import ROOT
from joyrm.joy14 import Joy14RewardModel
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect, summarize
from pulse_reward import Pulse
from rise_report import observe, paired
from v9_collect import ROLES, digest, read

OUT = Path("results/joy14.json")
LABELS = ("binary", "joy13", "joy14")


def source(tag):
    return json.loads((ROOT / (tag + ".json")).read_text())


def fight_view(f, loop):
    if f["last"] != loop["last"]["parts"][:3]:
        raise ValueError("different zone snapshot")
    zone_names = [
        [braid_report.name(key) if key else "未观测" for _, key, _ in zone]
        for zone in loop["last"]["cards"]
    ]
    if list(map(len, zone_names)) != f["last"]:
        raise ValueError("missing final instances")
    return {
        **f,
        "sly": {k: v for k, v in f["sly"].items() if k != "snapshots"},
        "pool": {
            "last": zone_names,
            "final_turn": loop["last"]["turn"],
            "minimum": loop["lowest"],
            "burns": loop["burn"],
            "unique_original": loop["original_burn"],
            "turns": [[m["turn"], m["pool"]] for m in loop["turns"]],
            "returns": [
                [m["turn"], braid_report.name(m["card"]), m["extra"]]
                for m in loop["returns"]
            ],
        },
    }


def details(g, r, high, v, loops=None):
    base = braid_report.describe(g, r, high, v)
    view = {k: base[k] for k in ("won", "floor", "cards", "reward", "high", "picks")}
    if g["won"]:
        if loops is None:
            loops = [inspect(b) for b in g["bosses"].values()]
        view.update(
            q=r["rule14"],
            previous=r["previous_reward"],
            fights=[
                fight_view(f, l) for f, l in zip(r["mechanisms"], loops, strict=True)
            ],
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
                "via",
                "block_absorbed",
                "burst_turn",
                "assisted",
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
                q = r["rule14"]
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
                    paid_auto=sum(f["flow"]["paid"] for f in fs),
                    via=sum(f["flow"]["via"] for f in fs),
                    block_absorbed=sum(f["flow"]["block"] for f in fs),
                    burst_turn=sum(f["flow"]["peak"] > 0.25 for f in fs),
                    assisted=sum(f["flow"]["assisted"] > 0 for f in fs),
                    strength_observed=sum(f["strength_uplift"] > 0 for f in fs),
                    burned=sum(f["active"] for f in fs),
                    rapid=sum(f["replayed_after"] for f in fs),
                    any_reuse=int(q["reuse"] > 0),
                    both_mechanism=int(q["realization"] > 0),
                )
            rows.append(row)
            views[h, s] = details(
                g, r, bool(row["high"]), v, loops[-1] if g["won"] else None
            )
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


def panel_report(panel, old, entries):
    stats, rows, views = {}, {}, {}
    for k in LABELS:
        stats[k], rows[k], views[k] = entries[k, panel]
        x = stats[k]["overall"]
        print(panel, k, x["wins"], x["high"], flush=True)
        if k != "joy14":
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
            for a, b in zip(rows[k][h], rows["joy14"][h], strict=True)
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
            k: paired({"binary": rows[k], "rise": rows["joy14"]}) for k in LABELS[:-1]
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
    html = Path("joy14_review.html").read_text()
    assert html.count("__DATA__") == 1
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    (ROOT / "rewards.html").write_text(
        html.replace("__DATA__", blob.replace("<", r"\u003c"))
    )


def pooled(entries, reference):
    """Sample openings within each panel. Keep both heroes and both policies together."""
    rng = np.random.default_rng(1402)
    draws = {k: [] for k in (reference, "joy14")}
    original = {k: [] for k in draws}
    seen = set()
    for panel, starts in trial.PANELS.items():
        if seen.intersection(starts):
            raise ValueError("overlapping panels")
        seen.update(starts)
        n = len(starts)
        ix = rng.integers(0, n, (5000, n))
        for k, samples in draws.items():
            rows = entries[k, panel][1]
            x = np.array(
                [
                    [
                        sum(rows[h][i][q] for h in ROLES)
                        for q in ("wins", "high", "reward")
                    ]
                    for i in range(n)
                ]
            )
            samples.append(x[ix].sum(1))
            original[k].append(x.sum(0))

    def stats(x):
        w, u, r = x.T
        n = len(seen) * len(ROLES)
        return np.array([w / n, u / w, u / n, r / n]).T

    def diff(d):
        return stats(sum(d["joy14"])) - stats(sum(d[reference]))

    limits = np.quantile(diff(draws), [0.025, 0.975], axis=0)
    return {
        k: [v, *q]
        for k, v, q in zip(
            ("wins", "share", "overall", "reward"),
            diff(original),
            limits.T,
            strict=True,
        )
    }


def main(wait_seconds=0):
    rm.load()
    judge = Joy14RewardModel()
    v = load_vocab()
    old = json.loads(CONTROL.read_text())
    summary = source("joy14/summary")
    results = {
        "baseline": old["baseline"],
        "judge": digest(rm.PACKAGE),
        "observer": digest(mesh_observe.OBSERVER),
        "actors": {k: list(map(digest, trial.actors(k))) for k in LABELS},
        "updates": {k: summary[k] for k in ("delta", "path", "solve", "signal")},
        "sources": {
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("joy14_*.py")),
                Path("joyrm/joy14.py"),
                Path("joy14_review.html"),
            ]
        },
    }
    for k in (
        "probe",
        "context",
        "held",
        "choices",
        "forks",
        "attribution",
        "prior",
        "recurrence",
    ):
        results["menus" if k == "choices" else k] = source(k)
    for k in ("signals", "counts"):
        results[k] = source("payments")[k]
    for a, b in (("rules", "joy14"), ("joy13", "joy13"), ("binary", "binary")):
        actor = results["actors"][b][-1]
        if (
            results["forks"]["weights"][b] != actor
            or results["menus"]["weights"][a] != actor
            or results["context"][a]["context"]["actor"] != actor
            or (a != "joy13" and results["probe"]["actors"][a] != actor)
        ):
            raise ValueError("unmatched draft head")
    data = {"examples": examples(judge, v)}
    entries = {}
    deadline = time.monotonic() + wait_seconds
    for k in LABELS:
        for panel, starts in trial.PANELS.items():
            d = trial.folder(panel, k)
            while time.monotonic() < deadline and len(list(d.glob("*.gz"))) < len(
                starts
            ) * len(ROLES):
                time.sleep(5)
            entries[k, panel] = measure(panel, k, old["baseline"], judge, v)
            print("scored", panel, k, flush=True)
    results["pooled"] = {k: pooled(entries, k) for k in LABELS[:-1]}
    for panel in trial.PANELS:
        results[panel], data[panel] = panel_report(panel, old, entries)
    render(data)
    write(OUT, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--wait-seconds", type=int, default=0)
    main(cli.parse_args().wait_seconds)
