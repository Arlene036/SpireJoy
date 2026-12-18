"""The same frozen Pulse comparison for every arm. Only the new logs have caller IDs."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

import braid_report
import joy16_common
import joy16_eval as trial
import joy16_rewards as rm
import mesh_observe
from effect_rules import load_vocab
from joy14_report import OUT as CONTROL
from joy14_report import details
from joy16_observe import BINARY, ROOT
from joy16_replay import strip
from joyrm.joy16 import Joy16RewardModel
from joyrm.lineage import transfers
from joyrm.wake import thin
from junction_data import write
from mesh_loop import inspect, summarize
from pulse_reward import Pulse
from rise_report import observe
from v2_blind import LABELS as LOCAL
from v9_collect import ROLES, digest, read
from v9_score import finish_play, raw

OUT = Path("results/joy16.json")
LABELS = ("binary", "joy14", "joy16")


def resource_rows(b):
    """Names below are for the local audit page only."""
    graph = raw(b, detail=True)
    _, calls, _ = transfers(b, graph)
    nodes = graph["nodes"]
    sites = dict(b["resources"])
    names = {
        a[1]: braid_report.name(a[2])
        for _, (_, _, _, a) in b["events"]
        if a[0] == "play"
    }
    rows = []
    stack = []
    for j, (turn, _, _, a) in b["events"]:
        if a[0] == "play":
            stack.append(j)
        elif a[0] == "finish":
            finish_play(stack, nodes, a[1])
        elif j in calls:
            kind, uid = calls[j]
            site = sites[j][0]
            if kind == "play":
                label = names[nodes[uid]]
            elif kind == "relic":
                key = Path(site).stem.upper()
                label = "遗物 · " + LOCAL["relic"].get(key + ".title", key)
            elif kind == "power":
                label = "能力 · " + names[uid]
            else:
                label = {
                    "power_group": "能力 · 多份生效",
                    "unbound_relic": "遗物 · 实例不明",
                    "potion": "药水",
                    "unknown": "来源待核实",
                }[kind]
            event = (
                "回费 +" + str(a[1])
                if a[0] == "gain"
                else "抽到 " + braid_report.name(a[2])
            )
            top = names[nodes[stack[-1]]] if stack else "—"
            rows.append([turn, j, event, top, label])
    return rows


def view(g, r, high, v):
    d = details(g, r, high, v)
    if g["won"]:
        d["q"] = r["rule16"]
        for f, b in zip(d["fights"], g["bosses"].values(), strict=True):
            f["resource_rows"] = resource_rows(b)
    return d


def examples():
    judge = Joy16RewardModel()
    v = load_vocab()
    data = {}
    for k in ("loop", *rm.CASES):
        g = source(k)
        r = judge.evaluate(g)
        if json.loads(json.dumps(r)) != source(k + "-receipt"):
            raise ValueError("example drift")
        data[k] = view(g, r, None, v)
    for k in (122, 123, 10):
        g = source(f"controls/{k}")
        data[f"control{k}"] = view(g, judge.evaluate(g), None, v)
    return data


def render(data):
    html = Path("joy16_review.html").read_text()
    assert html.count("__DATA__") == 1
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (ROOT / "rewards.html").write_text(
        html.replace("__DATA__", body.replace("<", r"\u003c"))
    )


def source(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def measure(panel, role, judge, v, ref):
    pulse = Pulse(role)
    rows = []
    stats = Counter()
    cards = {k: [0] * 4 for k in ref}
    views = []
    pools = []
    for s in trial.PANELS[panel]:
        (g,) = read(trial.folder(panel, "joy16") / f"{role}-{s}.gz")
        w = int(g["won"])
        r = judge.evaluate(g)

        class Receipt:
            def evaluate(self, game, receipt=r):
                return receipt

        row = observe(thin(mesh_observe.strip(strip(g))), Receipt(), pulse, v)
        row["legacy_payment"] = r.get("previous_reward", 0.0) if w else 0.0
        rows.append(row)
        views.append(
            {
                "hero": role,
                "opening": s,
                "results": {"joy16": view(g, r, bool(row["high"]), v)},
            }
        )
        if not w:
            continue
        for k, values in braid_report.acquisition(g, r, cards).items():
            cards[k] = [x + y for x, y in zip(cards[k], values, strict=True)]
        q = r["rule16"]
        row.update(
            F=r["friction"], **{k: q[k] for k in ("P", *rm.TERMS)}, **q["styles"]
        )
        for b, f in zip(g["bosses"].values(), r["mechanisms"], strict=True):
            loop = inspect(b)
            pools.append(loop)
            stats.update(
                battles=1,
                at_most_eight=bool(loop["at_eight"]),
                cycle=bool(loop["cycle"]),
                sustained=bool(loop["sustained"]),
                active_burn=f["active"],
                recurring=bool(f["recurring"]),
                joint=f["joint_damage"],
                relic=f["relic_damage"],
                damage=f["damage"],
                paid_auto=f["flow"]["paid"],
                via=f["flow"]["via"],
            )
            stats.update({"caller_" + k: x for k, x in f["provenance"].items()})
    wins = [r for r in rows if r["wins"]]
    return (
        {
            "starts": len(rows),
            "legacy_payment": sum(r["legacy_payment"] for r in rows) / len(rows),
            "payment": mean(r["reward"] for r in rows),
            "wins": len(wins),
            "high": sum(r["high"] for r in wins),
            "mean_win": {
                k: mean(r[k] for r in wins)
                for k in ("size", "J", "P", "F", "closing_gain", *rm.TERMS, *rm.CASES)
            },
            "counts": {
                k: sum(r[k] for r in wins) for k in ("active", "draws", "self_high")
            },
            "skips": [sum(r[k] for r in rows) for k in ("skips", "menus")],
            "picks": {
                k: [sum(r[c][k] for r in rows) for c in ("taken", "offered")]
                for k in cards
            },
            "held_played_both_core": cards,
            "battles": stats,
            "circulation": summarize(pools),
        },
        views,
        [(r["wins"], r["high"]) for r in rows],
    )


def baseline(panel, role, label, prev):
    pulse = Pulse(role)
    counts = []
    for s in trial.PANELS[panel]:
        (g,) = read(trial.check(panel, label) / f"{role}-{s}.gz")
        high = (
            g["won"]
            and pulse.target(thin(mesh_observe.strip(g))) >= pulse.reference["cut"]
        )
        counts.append((int(g["won"]), int(high)))
    if (
        np.sum(counts, axis=0).tolist() != [prev["wins"], prev["high"]]
        or len(counts) != prev["starts"]
    ):
        raise ValueError("different archived panel")
    return counts


def paired(rows, roles=ROLES):
    rng = np.random.default_rng(1601)
    seen = set()
    draws = {k: np.zeros((5001, 2), dtype=float) for k in LABELS}
    for panel, starts in trial.PANELS.items():
        if seen.intersection(starts):
            raise ValueError("overlapping panels")
        seen.update(starts)
        n = len(starts)
        ix = rng.integers(0, n, (5000, n))
        for k in LABELS:
            x = sum(np.asarray(rows[panel, k, h]) for h in roles)
            if x.shape != (n, 2):
                raise ValueError("unaligned actors")
            draws[k] += np.vstack((x.sum(0), x[ix].sum(1)))

    def score(x):
        w, z = x.T
        n = len(seen) * len(roles)
        return np.array(
            [w / n, np.divide(z, w, out=np.full_like(w, np.nan), where=w > 0), z / n]
        ).T

    delta = {}
    for k in LABELS[:-1]:
        a = score(draws["joy16"]) - score(draws[k])
        if not np.isfinite(a).all():
            raise ValueError("undefined highlight share")
        lo, hi = np.quantile(a[1:], [0.025, 0.975], axis=0)
        delta[k] = dict(
            zip(
                ("win", "share", "overall"),
                np.array([a[0], lo, hi]).T.tolist(),
                strict=True,
            )
        )
    return delta


def main(wait_seconds=0):
    rm.load()
    old = json.loads(CONTROL.read_text())
    info = source("joy16/summary")
    results = {
        "baseline": old["baseline"],
        "judge": digest(rm.PACKAGE),
        "observer": digest(BINARY),
        "actors": {k: list(map(digest, trial.actors(k))) for k in LABELS},
        "updates": {k: info[k] for k in ("delta", "path", "solve", "signal")},
        "sources": {
            str(p): digest(p)
            for p in [
                *sorted(Path(".").glob("joy16_*.py")),
                Path("joyrm/joy16.py"),
                Path("joyrm/lineage.py"),
                Path("probes/origin.rs"),
                Path("probes/origin_checks.rs"),
                Path("joy16_review.html"),
                CONTROL,
            ]
        },
    }
    for k in (
        "context",
        "probe",
        "choices",
        "held",
        "origins",
        "forks",
        "suffix",
        "support",
        "temperature",
        "margins",
    ):
        results["menus" if k == "choices" else k] = source(k)
    for k in ("signals", "counts"):
        results[k] = source("payments")[k]
    for a, b in (("rules", "joy16"), ("joy14", "joy14"), ("binary", "binary")):
        actor = results["actors"][b][-1]
        if (
            results["forks"]["weights"][b] != actor
            or results["menus"]["weights"][a] != actor
            or results["context"][a]["context"]["actor"] != actor
            or (a != "joy14" and results["probe"]["actors"][a] != actor)
        ):
            raise ValueError("unmatched policy")
    for k in ("binary", "joy16"):
        if (
            results["actors"][k] != results["suffix"]["weights"][k]
            or results["actors"][k][-1] != results["margins"]["weights"][k]
        ):
            raise ValueError("stale diagnostic")
    for k in ("joy14", "joy16"):
        if results["temperature"]["weights"][k] != results["actors"][k][-1]:
            raise ValueError("different temperature pilot checkpoint")
    data = {"examples": examples()}
    judge = Joy16RewardModel()
    v = load_vocab()
    rows = {}
    deadline = time.monotonic() + wait_seconds
    for panel in trial.PANELS:
        stats = {k: {} for k in LABELS}
        data[panel] = []
        for k in LABELS:
            dest = trial.folder(panel, k)
            while time.monotonic() < deadline and len(list(dest.glob("*.gz"))) < len(
                trial.PANELS[panel]
            ) * len(ROLES):
                time.sleep(5)
            trial.check(panel, k)
            for h in ROLES:
                if k == "joy16":
                    stats[k][h], views, rows[panel, k, h] = measure(
                        panel, h, judge, v, old["baseline"][h]["community"]
                    )
                    data[panel].extend(views)
                else:
                    if results["actors"][k] != old["actors"][k]:
                        raise ValueError("different reference")
                    prev = old[panel]["stats"][k][h]
                    rows[panel, k, h] = baseline(panel, h, k, prev)
                    stats[k][h] = {
                        f: prev[f]
                        for f in (
                            "starts",
                            "wins",
                            "high",
                            "picks",
                            "held_played_both_core",
                            "skips",
                        )
                    }
                    stats[k][h]["legacy_payment"] = prev["reward"]
                    stats[k][h]["mean_win"] = {
                        f: prev["mean_win"][f] for f in ("size", "F", "closing_gain")
                    }
                    stats[k][h]["counts"] = {
                        f: prev["counts"][f] for f in ("active", "draws")
                    }
                    stats[k][h]["circulation"] = prev["loops"]["combined"]
                    stats[k][h]["battles"] = {
                        f: prev["loops"]["combined"][f]
                        for f in ("at_most_eight", "cycle", "sustained", "battles")
                    }
            stats[k]["overall"] = {
                f: sum(stats[k][h][f] for h in ROLES)
                for f in ("starts", "wins", "high")
            }
            print(panel, k, stats[k]["overall"], flush=True)
        results[panel] = {"stats": stats}
    results["pooled"] = {
        "overall": paired(rows),
        **{h: paired(rows, [h]) for h in ROLES},
    }
    results["common"] = joy16_common.compare()
    render(data)
    write(OUT, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--wait-seconds", type=int, default=0)
    main(cli.parse_args().wait_seconds)
