"""Pair the natural starts separately from the 2 × 2 post-intervention experiment."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

import braid_fit
import braid_forks
import braid_rewards
import wake_eval
import wake_observe
import wake_report
from braid_forks import ROOT
from canopy_trial import DEV
from effect_rules import load_vocab
from joyrm.braid import BraidRewardModel
from joyrm.realized import timeline
from joyrm.wake import thin
from junction_data import write
from pulse_reward import Pulse
from rise_report import paired
from v2_blind import deck, name
from v9_collect import ROLES, digest, read

OUT = Path("results/braid-plus.json")
MODES = ("binary", "build", "combat", "braid")
CASES = ("growth", "rejected", "stranded", "isolation", "return", "delayed", "passive")


def source(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def describe(g, r, high, v):
    picks = []
    for _, floor, opts, chosen, _ in g.get("picks", []):
        names = [
            name(v[k][1]) if kind == 17 else ("跳过" if kind == 18 else f"动作 {kind}")
            for kind, k in opts
        ]
        picks.append([floor, names[chosen], names])
    row = {
        "won": g["won"],
        "floor": g.get("floor"),
        "cards": deck(g["deck"]),
        "reward": r["reward"],
        "high": high,
        "picks": picks,
        "removed": g.get("removals"),
    }
    if not g["won"]:
        return row
    fights = []
    for f, stats, b in zip(
        r["growth_flow"], r["growth"], g["bosses"].values(), strict=True
    ):
        hits = Counter()
        keys = {str(t["index"]): name(t["key"]) for t in f["grants"]}
        for hit in f["hits"]:
            providers = " + ".join(sorted({keys[idx] for idx in hit["sources"]}))
            hits[providers + " → " + name(hit["key"])] += hit["damage"]
        fights.append(
            {
                "start": stats["opening"],
                "end": stats["closing"],
                "score": f["score"],
                "hits": hits.most_common(5),
                "gains": [
                    [
                        b["events"][t["index"]][1][0],
                        name(t["key"]),
                        t["gain"],
                        t["kept"],
                    ]
                    for t in f["grants"]
                ],
            }
        )
    row.update(
        J=r["joy"],
        P=r["realized"],
        C=r["combat"],
        U=r["conversion"],
        S=r["scaling"],
        E=r["recurrence"],
        cost=r["gap_cost"],
        growth=r["growth_bonus"],
        old=r["wake_scaling"],
        core=name(r["matches"][0]["anchor"]) if r["realized"] else None,
        links=[
            [
                name(m["anchor"]),
                m["family"],
                m["credit"],
                [
                    [
                        [turn, name(k), num]
                        for (turn, k), num in sorted(
                            Counter((a["turn"], a["partner"]) for a in proofs).items()
                        )
                    ]
                    for proofs in m["proofs"]
                ],
            ]
            for m in r["matches"]
            if m["credit"] > 0
        ],
        fights=fights,
        audit=[
            [
                name(a["key"]),
                a["draws"],
                a["severity"],
                sorted({v for missing in a["missing_roles"].values() for v in missing}),
            ]
            for a in r["audit"]
        ],
    )
    return row


def follow_card(g, r, key):
    """Track permanent plays of this type. Never infer a specific copy from its name."""
    retained = sum(k == key for k, _ in g["deck"])
    if not g["won"]:
        return {"copies": retained, "played": None, "gap": None}
    played = [
        sum(not p.generated and p.key == key for p in timeline(b)[1].values())
        for b in g["bosses"].values()
    ]
    gap = max((a["severity"] for a in r["audit"] if a["key"] == key), default=0.0)
    return {"copies": retained, "played": played, "gap": gap}


def uptake(batch):
    # Compare policies on the same forced card, separate losses and conditioning.
    rows = [r["results"] for r in batch if r["action"] != 3]
    usage = {}
    for mode in MODES:
        a = [p[mode]["follow"] for p in rows if p[mode]["won"]]
        usage[mode] = {
            "forced": len(rows),
            "wins": len(a),
            "retained": sum(t["copies"] > 0 for t in a),
            "played": sum(any(t["played"]) for t in a),
            "both": sum(all(t["played"]) for t in a),
            "flagged": sum(t["gap"] > 0 for t in a),
        }
    cross = {}
    for mode in MODES[1:]:
        shared = [
            [any(p[k]["follow"]["played"]) for k in ["binary", mode]]
            for p in rows
            if p["binary"]["won"] and p[mode]["won"]
        ]
        cross[mode] = {
            "shared_wins": len(shared),
            "only_control": shared.count([True, False]),
            "only_treatment": shared.count([False, True]),
        }
    return {"modes": usage, "shared": cross}


def fork_stats(data):
    result = {}
    for hero in (*ROLES, "overall"):
        batch = [r for r in data if hero in ("overall", r["hero"])]
        seeds = sorted({r["seed"] for r in batch})
        if not seeds or Counter(
            (r["seed"], r["hero"], r["action"]) for r in batch
        ) != Counter(
            (s, h, i)
            for s in seeds
            for h in (ROLES if hero == "overall" else [hero])
            for i in range(4)
        ):
            raise ValueError("missing paired interventions")
        main = {}
        for k in MODES:
            rows = [r["results"][k] for r in batch]
            main[k] = {
                "starts": len(rows),
                "wins": sum(g["won"] for g in rows),
                "high": sum(g["high"] for g in rows),
                "reward": mean(g["reward"] for g in rows),
                "removals": sum(g["removed"] for g in rows),
            }
        # Treatments use identical opening, forced card and decision rule.
        # Resample the opening, retaining both characters and all four arms.
        sample = np.random.default_rng(547).integers(0, len(seeds), (5000, len(seeds)))
        effects = {}
        for target in ("won", "high", "reward"):
            x = np.array(
                [
                    [
                        [r["results"][k][target] for k in MODES]
                        for r in batch
                        if r["seed"] == s
                    ]
                    for s in seeds
                ]
            ).mean(1)
            a, b, c, d = x.T

            def interval(delta, sample=sample):
                return [
                    float(np.mean(delta)),
                    *np.quantile(delta[sample].mean(1), [0.025, 0.975]).tolist(),
                ]

            effects[target] = {
                "build": interval(((b - a) + (d - c)) / 2),
                "combat": interval(((c - a) + (d - b)) / 2),
                "interaction": interval(d - b - c + a),
                "joint": interval(d - a),
            }
        result[hero] = {
            "modes": main,
            "effects": effects,
            "seeds": len(seeds),
            "uptake": uptake(batch),
        }
    return result


def paired_forks(judge, pulses, v):
    data = []
    for group in zip(*(braid_forks.panel(k) for k in MODES), strict=True):
        key, menu, _ = group[0]
        if any((k, m) != (key, menu) for k, m, _ in group):
            raise ValueError("different treatment menus")
        hero, seed = key.split("-")
        offers = [name(v[i][1]) if t == 17 else "跳过" for t, i in menu[2]]
        for j in range(4):
            treatment = {}
            for label, (_, _, games) in zip(MODES, group, strict=True):
                g = games[j]
                p = pulses[hero]
                high = g["won"] and p.target(thin(g)) >= p.reference["cut"]
                r = judge.evaluate(g)
                treatment[label] = describe(g, r, bool(high), v)
                if j != 3:
                    k = v[menu[2][j][1]][1]
                    treatment[label]["follow"] = {
                        "card": name(k),
                        **follow_card(g, r, k),
                    }
            data.append(
                {
                    "hero": hero,
                    "seed": seed,
                    "floor": menu[1],
                    "choices": offers,
                    "action": j,
                    "original": menu[3],
                    "results": treatment,
                }
            )
    return data


def acquisition(g, r, keys):
    """Diagnostic only. Restrict plays to surviving permanent types in winning runs."""
    deck_names = {k.removesuffix("_CARD") for k, _ in g["deck"]}
    row = {}
    plays = [
        {
            p.key.removesuffix("_CARD")
            for p in timeline(b)[1].values()
            if not p.generated
        }
        for b in g["bosses"].values()
    ]
    confirmed = {
        m["anchor"].removesuffix("_CARD") for m in r["matches"] if m["credit"] > 0
    }
    for k in keys:
        row[k] = [
            int(k in deck_names),
            int(k in deck_names and any(k in f for f in plays)),
            int(k in deck_names and all(k in f for f in plays)),
            int(k in deck_names and k in confirmed),
        ]
    return row


def natural(judge, pulses, v):
    old = json.loads(wake_report.OUTPUT.read_text())
    raw = {}
    stats = {}
    paired_list = []
    for label, folder in (
        ("binary", wake_eval.check("binary")),
        ("wake", wake_eval.check("wake")),
        ("braid", braid_fit.check_eval()),
    ):
        raw[label] = {}
        stats[label] = {}
        for hero in ROLES:
            rows = []
            for s in DEV:
                (g,) = read(folder / f"{hero}-{s}.gz")
                row = wake_report.trace(g, judge, pulses[hero], v)
                r = judge.evaluate(g)
                if g["won"]:
                    row["card_use"] = acquisition(
                        g, r, old["baseline"][hero]["community"]
                    )
                    row["category"] = str(r["off_axis"])
                    row["old_score"] = r["wake_scaling"]
                    row["old_cost"] = r["wake_cost"]
                    row["two_growth"] = int(all(f["hits"] for f in r["growth_flow"]))
                    if not 0 <= r["scaling"] <= r["wake_scaling"] + 1e-9:
                        raise ValueError("unexplained increase in scaling")
                rows.append(row)
                if label != "wake":
                    j = ROLES.index(hero) * len(DEV) + s - DEV.start
                    if label == "binary":
                        paired_list.append(
                            {"hero": hero, "seed": str(s), "results": {}}
                        )
                    paired_list[j]["results"][label] = describe(
                        g, r, bool(row["high"]), v
                    )
            raw[label][hero] = rows
            stats[label][hero] = wake_report.report(
                rows, old["baseline"][hero]["community"]
            )
            if label != "braid":
                for k in ("wins", "high", "skips", "picks"):
                    if stats[label][hero][k] != old["results"][label][hero][k]:
                        raise ValueError("comparison changed")
            st = stats[label][hero]
            wins = [r for r in rows if r["wins"]]
            st["held_played_both_core"] = {
                k: [
                    sum(values)
                    for values in zip(*(r["card_use"][k] for r in wins), strict=True)
                ]
                for k in old["baseline"][hero]["community"]
            }
            st["old_paid"] = sum(r["old_score"] > 0 for r in wins)
            st["old_gap"] = sum(r["old_cost"] > 0 for r in wins)
            st["two_growth"] = sum(r["two_growth"] for r in wins)
            st["grade_paid"] = Counter(r["category"] for r in wins if r["cost"] > 0)
        stats[label]["overall"] = wake_report.report(
            [r for h in ROLES for r in raw[label][h]], []
        )
    return (
        paired_list,
        stats,
        paired({"binary": raw["binary"], "rise": raw["braid"]}),
        old["baseline"],
    )


def passive_case():
    """Replay the training case that exposed a missed status source. Used here for illustration only."""
    key = "Ironclad-97060001"
    stamp, g = read(wake_observe.ROOT / "capture/natural" / (key + ".gz"))
    (receipt,) = braid_rewards.isolated([g])
    kept = [sum(t["kept"] for t in v["grants"]) for v in receipt["growth_flow"]]
    if (
        stamp[1] != digest(wake_observe.BINARY)
        or receipt["reward"] != braid_rewards.load()["natural"][key][0]
        or kept != [34, 61]
        or any(
            t["mode"] != "trigger" for v in receipt["growth_flow"] for t in v["grants"]
        )
        or receipt["scaling"] <= 0
    ):
        raise ValueError("passive growth regression")
    write(ROOT / "passive.json", g)
    write(ROOT / "passive-receipt.json", receipt)
    return {
        "closing": [f["closing"] for f in receipt["growth"]],
        "retained": kept,
        "S": receipt["scaling"],
        "bonus": receipt["growth_bonus"],
    }


def main():
    trial = braid_fit.validate()
    braid_rewards.load()
    judge = BraidRewardModel()
    pulses = {h: Pulse(h) for h in ROLES}
    v = load_vocab()
    anchors = paired_forks(judge, pulses, v)
    rows, stats, ci, reference = natural(judge, pulses, v)
    passive = passive_case()
    examples = {}
    for tag in CASES:
        g = source(tag)
        r = judge.evaluate(g)
        if json.loads(json.dumps(r)) != source(tag + "-receipt"):
            raise ValueError("changed receipt")
        examples[tag] = describe(g, r, None, v)
    payload = json.dumps(
        {"forks": anchors, "games": rows, "examples": examples},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    (ROOT / "review.html").write_text(
        Path("braid_review.html").read_text().replace("__DATA__", payload)
    )
    report = {
        "dev": [DEV.start, DEV.stop],
        "results": stats,
        "passive_regression": passive,
        "paired": ci,
        "baseline": reference,
        "forks": fork_stats(anchors),
        "actors": {
            "braid": trial["actors"],
            "binary": list(map(digest, wake_eval.actors("binary"))),
        },
        "training": source("payments")["counts"],
        "judge": digest(braid_rewards.PACKAGE),
        "sources": {
            f: digest(Path(f))
            for f in [
                "braid_fit.py",
                "braid_audit.py",
                "braid_repeat.py",
                "braid_forks.py",
                "braid_report.py",
                "joyrm/braid.py",
                "braid_rewards.py",
            ]
        },
    }
    for k in (
        "signals",
        "repeat",
        "alignment",
        "projection",
        "hold",
        "probe",
        "choices",
        "context",
    ):
        report["menus" if k == "choices" else k] = source(k)
    for label, acts in report["actors"].items():
        key = "rules" if label == "braid" else label
        if {
            report["menus"]["weights"][key],
            report["probe"]["actors"][key],
            report["hold"]["actors"][label],
            report["context"][key]["actor"],
        } != {acts[-1]}:
            raise ValueError("diagnostics from wrong checkpoint")
    if report["projection"]["actors"] != report["actors"]["braid"]:
        raise ValueError("projection checkpoint mismatch")
    write(OUT, report)
    print("paired", ci, "intervention", report["forks"]["overall"]["modes"])


if __name__ == "__main__":
    main()
