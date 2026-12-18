"""Independent metrics and local, paired terminal evidence for JoyRM 4."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from canopy_trial import DEV
from effect_rules import load_vocab
from joyrm.lasting import audit as lasting
from joyrm.rise import RiseRewardModel, closing_index
from junction_data import write
from pulse_report import draw_usage
from pulse_reward import Pulse
from relay_cache import paths
from rise_capture import ROOT
from rise_eval import check
from rise_fit import validate
from rise_replay import CAPTURE
from rise_rewards import TABLE
from v9_collect import ROLES, digest, read

ARCHIVE = Path("results/canopy.json")
OUTPUT = Path("results/rise.json")
LABELS = {"binary": "纯胜负", "rise": "Rise"}
HERO = {"Ironclad": "战士", "Silent": "猎人"}


def audit_boundaries(role):
    c = Counter()
    for path in sorted((CAPTURE / "natural").glob(role + "-*.gz")):
        _, points = read(path)
        (game,) = read(paths("binary", role, int(path.stem.split("-")[1]))[0][0])
        if not game["won"]:
            continue
        for k, p in points.items():
            s = p["strength"]
            i = p["opening_index"]
            e = game["bosses"][k]["events"]
            j = closing_index(e)
            gain = sum(
                v[2]
                for _, (t, _, _, v) in e[i + 1 : j + 1]
                if t and v[0] == "power" and v[1] == "Strength" and v[3] and v[2] > 0
            )
            c.update(
                fights=1,
                index_changed=j != len(s) - 1,
                corrected=s[-1] != s[j],
                overcount=gain > s[j] - s[i],
            )
    return c


def observe(game, judge, pulse, vocab):
    s = judge.evaluate(game)
    picked = Counter()
    offered = Counter()
    skips = menus = 0
    for _, _, options, c, _ in game["picks"]:
        names = {
            i: vocab[k][1].removesuffix("_CARD")
            for i, (kind, k) in enumerate(options)
            if kind == 17
        }
        if not names:
            continue
        menus += 1
        skips += options[c][0] == 18
        offered.update(set(names.values()))
        if c in names:
            picked[names[c]] += 1
    w = game["won"]
    row = {
        "wins": int(w),
        "high": int(w and pulse.target(game) >= pulse.reference["cut"]),
        "menus": menus,
        "skips": skips,
        "offered": offered,
        "taken": picked,
        "reward": s["reward"],
    }
    if not w:
        return row
    traces = lasting(game)
    repeat = bool(set.intersection(*[{x["source"] for x in fight} for fight in traces]))
    logs = list(game["bosses"].values())
    used = [draw_usage(b) for b in logs]
    row.update(
        delayed_both=int(repeat),
        delayed_no_credit=int(repeat and s["realized"] == 0),
        J=s["joy"],
        P=s["realized"],
        C=s["combat"],
        size=len(game["deck"]),
        paid=int(s["growth_bonus"] > 0),
        penalty=int(s["gap_cost"] > 0),
        S=s["scaling"],
        self_high=int(s["joy"] >= 0.7),
        repeated=int(bool(s["credited"]) and all(s["matches"][0]["proofs"])),
        closing_gain=mean(p["net"] for p in s["growth"]),
        hits_supported=mean(p["sustained"] for p in s["growth"]),
        bonus=s["growth_bonus"],
        cost=s["gap_cost"],
        turns=sum(max(e[1][0] for e in b["events"]) for b in logs),
        active=sum(a for a, _ in used),
        draws=sum(n for _, n in used),
        late_only=sum(p["net"] > 0 and not p["score"] for p in s["growth"]),
        stale=int(s["previous_joy"] > (s["realized"] + s["combat"]) / 2),
        two_fight_stranding=int(
            any(len({t[0] for t in c["draws"]}) > 1 for c in s["stranded"])
        ),
        one_fight_stranding=int(
            any(
                len(c["draws"]) >= 2 and len({t[0] for t in c["draws"]}) == 1
                for c in s["stranded"]
            )
        ),
    )
    return row


def summarize(rows, keys):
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
                "turns",
                "P",
                "C",
                "S",
                "J",
                "closing_gain",
                "hits_supported",
                "bonus",
                "cost",
            )
        },
        "counts": {
            k: sum(r[k] for r in wins)
            for k in (
                "delayed_both",
                "delayed_no_credit",
                "paid",
                "penalty",
                "self_high",
                "repeated",
                "stale",
                "active",
                "draws",
                "two_fight_stranding",
                "one_fight_stranding",
                "late_only",
            )
        },
        "skips": [sum(r[k] for r in rows) for k in ("skips", "menus")],
        "picks": {
            key: [sum(row[k][key] for row in rows) for k in ("taken", "offered")]
            for key in keys
        },
    }


def paired(raw):
    # Resample openings, keeping both characters and both policies together.
    n = len(DEV)
    ids = np.random.default_rng(848).integers(0, n, (5000, n))

    def vector(label):
        return np.asarray(
            [
                [
                    sum(raw[label][role][i][k] for role in ROLES)
                    for k in ("wins", "high", "reward")
                ]
                for i in range(n)
            ]
        )

    def metrics(a):
        wins, high, reward = a.mean(axis=-2).T
        return np.array([wins / 2, high / wins, high / 2, reward / 2]).T

    a, b = vector("rise"), vector("binary")
    point = metrics(a) - metrics(b)
    ci = np.quantile(metrics(a[ids]) - metrics(b[ids]), [0.025, 0.975], axis=0)
    return {
        k: [float(v), float(low), float(high)]
        for k, v, (low, high) in zip(
            ("wins", "share", "overall", "reward"), point, ci.T, strict=True
        )
    }


def summarize_all():
    old = json.loads(ARCHIVE.read_text())["roles"]
    judge = RiseRewardModel()
    vocab = load_vocab()
    raw = {}
    stats = {}
    for tag in LABELS:
        where = check(tag)
        raw[tag] = {}
        stats[tag] = {}
        for role in ROLES:
            pulse = Pulse(role)
            rows = [
                observe(read(where / f"{role}-{i}.gz")[0], judge, pulse, vocab)
                for i in DEV
            ]
            raw[tag][role] = rows
            report = summarize(rows, old[role]["community"])
            if tag == "binary":
                ref = old[role]["policies"][tag]
                if any(report[k] != ref[k] for k in ("wins", "high", "picks")):
                    raise ValueError("control mismatch")
            stats[tag][role] = report
        stats[tag]["overall"] = summarize(
            [r for group in raw[tag].values() for r in group], []
        )
    shared = {}
    for role in ROLES:
        pairs = [
            (a, b)
            for a, b in zip(raw["binary"][role], raw["rise"][role], strict=True)
            if a["wins"] and b["wins"]
        ]
        shared[role] = {
            "wins": len(pairs),
            "difference": {
                k: mean(b[k] - a[k] for a, b in pairs)
                for k in (
                    "size",
                    "closing_gain",
                    "hits_supported",
                    "turns",
                    "penalty",
                    "J",
                )
            },
        }
    out = {
        "dev": [DEV.start, DEV.stop],
        "results": stats,
        "signal": json.loads((ROOT / "signal.json").read_text()),
        "paired": paired(raw),
        "shared": shared,
        "training": json.loads(TABLE.read_text())["counts"],
        "actors": validate()["actors"],
        "archive": digest(ARCHIVE),
        "model": json.loads(TABLE.read_text())["signature"]["model"],
        "boundaries": {r: audit_boundaries(r) for r in ROLES},
    }
    write(OUTPUT, out)
    print(json.dumps({k: v["overall"] for k, v in stats.items()}))
    print(out["paired"])


def gallery():
    from judge_cards import describe
    from v2_blind import name

    model = RiseRewardModel()
    data = {
        "version": 4,
        "primary": "rise",
        "trained": ["rise"],
        "ids": list(DEV),
        "labels": LABELS,
        "games": {},
    }
    for label in LABELS:
        where = check(label)
        data["games"][label] = {}
        for role in ROLES:
            views = []
            for s in DEV:
                (g,) = read(where / f"{role}-{s}.gz")
                r = describe(g, model)
                for x in r.get("stranded", []):
                    x["key"] = name(x["key"])
                r["lasting"] = lasting(g)
                for records in r["lasting"]:
                    for entry in records:
                        entry["source"] = name(entry["source"])
                        for t in entry["turns"]:
                            t["attack"] = name(t["attack"])
                views.append(r)
            data["games"][label][role] = views
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (ROOT / "rewards.html").write_text(
        Path("judge_cards.html").read_text().replace("{{payload}}", payload)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", action="store_true")
    if parser.parse_args().gallery:
        gallery()
    else:
        summarize_all()
