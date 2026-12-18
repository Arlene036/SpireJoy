"""Evaluate the two policies with one terminal scorer and the fixed external proxy."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from canopy_trial import DEV
from effect_rules import load_vocab
from joyrm.lasting import audit as lasting
from joyrm.tandem import TandemRewardModel
from junction_data import write
from pulse_reward import Pulse
from rise_report import ARCHIVE, observe, paired, summarize
from tandem_collect import ROOT
from tandem_eval import actors, check
from tandem_fit import validate
from tandem_rewards import TABLE
from v9_collect import ROLES, digest, read

OUTPUT = Path("results/tandem.json")
LABELS = {"binary": "纯胜负", "tandem": "Tandem"}


def trace(game, judge, pulse, vocab):
    row = observe(game, judge, pulse, vocab)
    if row["wins"]:
        s = judge.evaluate(game)
        row["U"] = s["conversion"]
        row["rejected"] = len(s["rejected_returns"])
        row["stranded_keys"] = [x["key"] for x in s["stranded"] if len(x["draws"]) >= 2]
        row["increased"] = s["reward"] > s["echo_reward"]
        row["decreased"] = s["reward"] < s["echo_reward"]
        for key in ("delayed_growth", "granted_return"):
            row[key] = any(m["family"] == key and m["credit"] > 0 for m in s["matches"])
        row["credited"] = s["credited"] or "none"
    return row


def stats_for(rows, keys):
    report = summarize(rows, keys)
    wins = [r for r in rows if r["wins"]]
    report["counts"].pop("stale")
    report["mean_win"]["U"] = mean(r["U"] for r in wins)
    report["counts"]["both_high"] = sum(r["self_high"] * r["high"] for r in wins)
    report["counts"]["rejected"] = sum(r["rejected"] for r in wins)
    report["stranded"] = Counter(k for r in wins for k in r["stranded_keys"])
    report["primary"] = Counter(r["credited"] for r in wins)
    for k in ("delayed_growth", "granted_return", "increased", "decreased"):
        report["counts"][k] = sum(r[k] for r in wins)
    return report


def summarize_all():
    if (
        validate("tandem")["training"] != validate("binary")["training"]
        or validate("tandem")["menu_errors"] != validate("binary")["menu_errors"]
    ):
        raise ValueError("different training observations")
    old = json.loads(ARCHIVE.read_text())["roles"]
    judge = TandemRewardModel()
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
                trace(read(where / f"{role}-{i}.gz")[0], judge, pulse, vocab)
                for i in DEV
            ]
            raw[tag][role] = rows
            report = stats_for(rows, old[role]["community"])
            stats[tag][role] = report
        stats[tag]["overall"] = stats_for(
            [r for group in raw[tag].values() for r in group], []
        )
    shared = {}
    for role in ROLES:
        pairs = [
            (a, b)
            for a, b in zip(raw["binary"][role], raw["tandem"][role], strict=True)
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
        "signal": json.loads((ROOT / "signals.json").read_text()),
        "terms": json.loads((ROOT / "terms.json").read_text()),
        "paired": paired({"binary": raw["binary"], "rise": raw["tandem"]}),
        "shared": shared,
        "training": json.loads(TABLE.read_text())["counts"],
        "actors": {tag: validate(tag)["actors"] for tag in LABELS},
        "baseline": {
            role: {
                "community": old[role]["community"],
                "instinct": old[role]["policies"]["instinct"],
            }
            for role in ROLES
        },
        "archive": digest(ARCHIVE),
        "model": json.loads(TABLE.read_text())["signature"]["package"],
        "hold": json.loads((ROOT / "hold.json").read_text()),
        "menus": json.loads((ROOT / "choices.json").read_text()),
        "held_alignment": json.loads((ROOT / "alignment.json").read_text()),
        "probe": json.loads((ROOT / "probe.json").read_text()),
        "context": json.loads((ROOT / "context.json").read_text()),
    }
    for tag, expected in out["hold"]["actors"].items():
        key = "rules" if tag == "tandem" else tag
        if (
            out["menus"]["weights"][key] != expected
            or out["context"][key]["actor"] != expected
            or (tag in LABELS and out["probe"]["actors"][key] != expected)
            or (tag in LABELS and digest(actors(tag)[-1]) != expected)
        ):
            raise ValueError("policy mismatch across diagnostics")
    write(OUTPUT, out)
    print(json.dumps({k: v["overall"] for k, v in stats.items()}))
    print(out["paired"])


def viewer(judge_type=TandemRewardModel):
    from judge_cards import describe
    from v2_blind import name

    model = judge_type()

    def view(g):
        r = describe(dict(g, floor=g.get("floor")), model)
        for x in r.get("review_only", []):
            x["key"] = name(x["key"])
        for x in r.get("stranded", []):
            x["key"] = name(x["key"])
        for x in r.get("rejected_returns", []):
            x["anchor"] = name(x["anchor"])
            x["partner"] = name(x["partner"])
        for f, b in zip(r.get("impacts", []), g["bosses"].values()):
            f["causes"] = [
                [idx, name(b["events"][idx][1][3][2]), b["events"][idx][1][0]]
                for idx in f["roots"]
            ]
        r["lasting"] = lasting(g)
        for records in r["lasting"]:
            for entry in records:
                entry["source"] = name(entry["source"])
                for t in entry["turns"]:
                    t["attack"] = name(t["attack"])
        return r

    return view


def gallery(
    root=ROOT,
    labels=LABELS,
    checker=check,
    make_view=viewer,
    version=6,
    primary="tandem",
    cases=("impact", "growth", "isolation", "rejected"),
):
    view = make_view()
    data = {
        "reviews": {
            key: view(json.loads((root / (key + ".json")).read_text())) for key in cases
        },
        "version": version,
        "primary": primary,
        "trained": [primary],
        "ids": list(DEV),
        "labels": labels,
        "games": {},
    }
    for label in labels:
        where = checker(label)
        data["games"][label] = {}
        for role in ROLES:
            views = []
            for s in DEV:
                (g,) = read(where / f"{role}-{s}.gz")
                views.append(view(g))
            data["games"][label][role] = views
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "rewards.html").write_text(
        Path("judge_cards.html").read_text().replace("{{payload}}", payload)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gallery", action="store_true")
    if parser.parse_args().gallery:
        gallery()
    else:
        summarize_all()
