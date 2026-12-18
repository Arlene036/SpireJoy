"""Assess the fitted actor and its matched win-only control with fixed opening seeds."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import tandem_eval
from canopy_trial import DEV
from effect_rules import load_vocab
from joyrm.realized import timeline
from joyrm.rise import UTILITY, isolation
from joyrm.wake import WakeRewardModel, thin
from junction_data import write
from pulse_reward import Pulse
from rise_report import ARCHIVE, observe, paired, summarize
from tandem_checks import opportunities
from tandem_fit import validate as reference
from tandem_report import gallery, viewer
from v9_collect import ROLES, digest, read
from wake_checks import weights
from wake_eval import actors, check
from wake_fit import validate
from wake_rewards import ROOT, TABLE, held

OUTPUT = Path("results/wake.json")
LABELS = {"binary": "纯胜负", "wake": "Wake"}
CASES = ("delayed", "stale", "growth", "isolation", "return", "abstain")


def coverage(bosses):
    """Positive target-health changes within live player scopes versus unassigned hits."""
    result = Counter()
    for b in bosses:
        events, plays = timeline(b)
        live = {idx for p in plays.values() for idx, _ in p.events["hit"]}
        for i, (_, _, _, a) in events:
            if a[0] != "hit":
                continue
            n = max(0, a[2] - max(0, a[3]))
            result["total"] += n
            result["player_scope" if i in live else "unassigned"] += n
    if result["player_scope"] + result["unassigned"] != result["total"]:
        raise ValueError("overlapping damage")
    return result


def gap_flow(game, judge, receipt):
    """Audit one name per run, including general utility omitted from the penalty."""
    roles = {}
    for k, upgrade in game["deck"]:
        if k in judge.eligible:
            roles.setdefault(k, set()).update(judge.catalog[k][int(upgrade)])
    bosses = list(game["bosses"].values())
    rows = isolation(
        receipt, [{"key": k} for k in roles], bosses, [timeline(b) for b in bosses]
    )
    audit = {a["key"]: a["decision"] for a in receipt["audit"]}
    result = Counter()
    for row in rows:
        k = row["key"]
        if len({i for i, _ in row["draws"]}) < 2:
            continue
        result["unused"] += 1
        if roles[k] & UTILITY:
            result["utility"] += 1
        elif k not in audit:
            result["partner"] += 1
        else:
            result[audit[k]] += 1
    if result["unsupported"] > 0 and not receipt["off_axis"]:
        raise ValueError("gap audit disagrees")
    return result


def trace(g, judge, pulse, vocab):
    r = judge.evaluate(g)

    class Receipt:
        def evaluate(self, game):
            return r

    row = observe(thin(g), Receipt(), pulse, vocab)
    if row["wins"]:
        hits = [x for f in r["evidence"] for x in f["returns"]]
        row.update(
            flow=gap_flow(g, judge, r),
            damage=coverage(g["bosses"].values()),
            tail=Counter(
                {
                    k: sum(x[k] for x in r["delayed"])
                    for k in ["eligible", "matched", "linked"]
                }
            ),
            delay_paid=int(any(x["linked"] for x in r["delayed"])),
            excluded=sum(len(x["excluded"]) for x in r["evidence"]),
            direct=r["direct_combat"],
            U=r["conversion"],
            E=r["recurrence"],
            return_bonus=r["return_bonus"],
            return_paid=int(bool(hits)),
            late_paid=int(any(x["turn"] > 6 for x in hits)),
            gap_before=int(r["tandem_cost"] > 0),
            gap_reasons=[x["decision"] for x in r["audit"]],
            planner=sorted(opportunities(g, r)),
            both_high=row["self_high"] * row["high"],
            first_route=r["credited"] or "none",
            joint=int(r["growth_bonus"] > 0 and r["realized"] > 0),
        )
    return row


def report(rows, keys):
    stats = summarize(rows, keys)
    wins = [r for r in rows if r["wins"]]
    for k in ("stale", "late_only"):
        stats["counts"].pop(k)
    for k in ("U", "E", "return_bonus", "direct"):
        stats["mean_win"][k] = mean(r[k] for r in wins)
    for k in (
        "return_paid",
        "late_paid",
        "gap_before",
        "joint",
        "both_high",
        "delay_paid",
        "excluded",
    ):
        stats["counts"][k] = sum(r[k] for r in wins)
    for k in ("planner", "gap_reasons"):
        stats[k] = Counter(x for r in wins for x in r[k])
    stats["flow"] = sum((r["flow"] for r in wins), Counter())
    stats["damage"] = sum((r["damage"] for r in wins), Counter())
    stats["tail"] = sum((r["tail"] for r in wins), Counter())
    stats["primary"] = Counter(r["first_route"] for r in wins)
    return stats


def metrics():
    trial = validate()
    control = reference("binary")
    if (
        trial["training"] != control["training"]
        or trial["menu_errors"] != control["menu_errors"]
    ):
        raise ValueError("unmatched training")
    old = json.loads(ARCHIVE.read_text())["roles"]
    judge = WakeRewardModel()
    vocab = load_vocab()
    raw, stats = {}, {}
    for tag in LABELS:
        folder = check(tag)
        raw[tag] = {}
        stats[tag] = {}
        for role in ROLES:
            pulse = Pulse(role)
            rows = [
                trace(read(folder / f"{role}-{i}.gz")[0], judge, pulse, vocab)
                for i in DEV
            ]
            raw[tag][role] = rows
            stats[tag][role] = report(rows, old[role]["community"])
        stats[tag]["overall"] = report([r for v in raw[tag].values() for r in v], [])
    ctrl = tandem_eval.check("binary")
    for p in check("binary").glob("*.gz"):
        if thin(read(p)[0]) != read(ctrl / p.name)[0]:
            raise ValueError("telemetry changed the control")
    prev = json.loads(Path("results/ember.json").read_text())["results"]["binary"]
    if any(
        prev[h][k] != stats["binary"][h][k]
        for h in ROLES
        for k in ("wins", "high", "picks", "skips")
    ):
        raise ValueError("control drift")
    common = {}
    for h in ROLES:
        both = [
            (a, b)
            for a, b in zip(raw["binary"][h], raw["wake"][h], strict=True)
            if a["wins"] and b["wins"]
        ]
        common[h] = {
            "wins": len(both),
            "delta": {
                k: mean(b[k] - a[k] for a, b in both)
                for k in ("size", "closing_gain", "turns", "J", "P", "E", "S", "high")
            },
        }
    out = {
        "common": common,
        "dev": [DEV.start, DEV.stop],
        "results": stats,
        "paired": paired({"binary": raw["binary"], "rise": raw["wake"]}),
        "training": json.loads(TABLE.read_text())["counts"],
        "actors": {"wake": trial["actors"], "binary": control["actors"]},
        "baseline": {
            h: {
                "community": old[h]["community"],
                "instinct": old[h]["policies"]["instinct"],
            }
            for h in ROLES
        },
        "model": digest(ROOT / "JoyRM-8.pyz"),
        "archive": digest(ARCHIVE),
    }
    for k in (
        "signals",
        "choices",
        "alignment",
        "probe",
        "context",
        "hold",
        "stress",
        "routes",
        "transfer",
        "sensitivity",
    ):
        out["menus" if k == "choices" else k] = json.loads(
            (ROOT / (k + ".json")).read_text()
        )
    for t in ("ember", "binary", "wake"):
        k = "rules" if t == "wake" else t
        a = digest(weights(k)[-1])
        if (
            a != out["hold"]["actors"][t]
            or a != out["menus"]["weights"][k]
            or a != out["context"][k]["actor"]
            or (t in LABELS and a != out["probe"]["actors"][k])
        ):
            raise ValueError("policy mismatch across diagnostics")
    write(OUTPUT, out)
    print(stats["wake"]["overall"], out["paired"])


def screens():
    from v2_blind import name

    render = viewer(WakeRewardModel)

    def view(g):
        r = render(g)
        for d in r.get("delayed", []):
            for item in d["packets"]:
                item["sources"] = {name(k): v for k, v in item["sources"].items()}
        for t in r.get("audit", []):
            t["key"] = name(t["key"])
        for e in r.get("evidence", []):
            for t in e["returns"] + e["excluded"]:
                t["key"] = name(t["key"])
        return r

    return view


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["metrics", "gallery", "forks"])
    mode = p.parse_args().mode
    if mode == "gallery":
        gallery(ROOT, LABELS, check, screens, 8, "wake", CASES)
    elif mode == "forks":
        from tandem_forks import main

        main(ROOT, 8, "wake", actors, screens, held, thin)
    else:
        metrics()
