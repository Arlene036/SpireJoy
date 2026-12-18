"""Assess the fitted actor and its matched win-only control with fixed opening seeds."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from canopy_trial import DEV
from effect_rules import load_vocab
from ember_eval import actors, check
from ember_fit import validate
from ember_rewards import ROOT, TABLE
from joyrm.ember import EmberRewardModel
from joyrm.realized import timeline
from junction_data import write
from pulse_reward import Pulse
from rise_report import ARCHIVE, observe, paired, summarize
from tandem_checks import opportunities
from tandem_fit import validate as reference
from tandem_report import gallery, viewer
from v9_collect import ROLES, digest, read

OUTPUT = Path("results/ember.json")
LABELS = {"binary": "纯胜负", "ember": "Ember"}
CASES = ("growth", "isolation", "return", "abstain")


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


def trace(g, judge, pulse, vocab):
    row = observe(g, judge, pulse, vocab)
    if row["wins"]:
        r = judge.evaluate(g)
        hits = [x for f in r["evidence"] for x in f["returns"]]
        row.update(
            damage=coverage(g["bosses"].values()),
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
    for k in ("U", "E", "return_bonus"):
        stats["mean_win"][k] = mean(r[k] for r in wins)
    for k in ("return_paid", "late_paid", "gap_before", "joint", "both_high"):
        stats["counts"][k] = sum(r[k] for r in wins)
    for k in ("planner", "gap_reasons"):
        stats[k] = Counter(x for r in wins for x in r[k])
    stats["damage"] = sum((r["damage"] for r in wins), Counter())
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
    judge = EmberRewardModel()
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
    prev = json.loads(Path("results/tandem.json").read_text())["results"]["binary"]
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
            for a, b in zip(raw["binary"][h], raw["ember"][h], strict=True)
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
        "paired": paired({"binary": raw["binary"], "rise": raw["ember"]}),
        "training": json.loads(TABLE.read_text())["counts"],
        "actors": {"ember": trial["actors"], "binary": control["actors"]},
        "baseline": {
            h: {
                "community": old[h]["community"],
                "instinct": old[h]["policies"]["instinct"],
            }
            for h in ROLES
        },
        "model": digest(ROOT / "JoyRM-7.pyz"),
        "archive": digest(ARCHIVE),
    }
    for k in ("signals", "choices", "alignment", "probe", "context", "hold", "stress"):
        out["menus" if k == "choices" else k] = json.loads(
            (ROOT / (k + ".json")).read_text()
        )
    for t in ("tandem", "binary", "ember"):
        a = digest(actors(t)[-1])
        k = "rules" if t == "ember" else t
        if (
            a != out["hold"]["actors"][t]
            or a != out["menus"]["weights"][k]
            or a != out["context"][k]["actor"]
            or (t in LABELS and a != out["probe"]["actors"][k])
        ):
            raise ValueError("policy mismatch across diagnostics")
    write(OUTPUT, out)
    print(stats["ember"]["overall"], out["paired"])


def screens():
    from v2_blind import name

    render = viewer(EmberRewardModel)

    def view(g):
        r = render(g)
        for t in r.get("audit", []):
            t["key"] = name(t["key"])
        for e in r.get("evidence", []):
            for t in e["returns"]:
                t["key"] = name(t["key"])
        return r

    return view


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["metrics", "gallery", "forks"])
    mode = p.parse_args().mode
    if mode == "gallery":
        gallery(ROOT, LABELS, check, screens, 7, "ember", CASES)
    elif mode == "forks":
        from tandem_forks import main

        main(ROOT, 7, "ember", actors, screens)
    else:
        metrics()
