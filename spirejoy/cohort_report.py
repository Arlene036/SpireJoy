"""Natural evaluation and a separate, smaller factorial test of tower substitutions."""

import json
from collections import Counter
from pathlib import Path

import braid_report
import cohort_audit
import cohort_fit
import cohort_rewards as rm
import wake_report
from canopy_trial import DEV
from cohort_rewards import ROOT
from effect_rules import load_vocab
from joyrm.cohort import CohortRewardModel
from junction_data import write
from pulse_reward import Pulse
from rise_report import paired
from v2_blind import name
from v9_collect import ROLES, digest, read
from v9_score import raw

OUT = Path("results/cohort.json")
CASES = ("growth", "isolation", "waived", "return", "delayed")


def source(key):
    return json.loads((ROOT / (key + ".json")).read_text())


def follow(boss):
    """A play on a later turn is distinct from a redraw, an exhaust or a discard."""
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    contributed = {node for _, node, value in graph["ledger"] if value > 0}
    pending = {}
    later = []
    for i, (t, _, _, e) in events:
        if e[0] == "draw":
            pending[e[1]] = (e[2], t)
        elif e[0] in ("gen", "play", "burn", "discard"):
            d = pending.pop(e[1], None)
            if d and d[1] < t and e[0] == "play" and d[0] == e[2]:
                later.append([name(e[2]), d[1], t, i in contributed])
    return later


def details(g, receipt, high, vocab):
    x = braid_report.describe(g, receipt, high, vocab)
    if g["won"]:
        x["later"] = [follow(b) for b in g["bosses"].values()]
        for audit, evidence in zip(x["audit"], receipt["audit"], strict=True):
            audit.append(evidence["observed_severity"])
    return x


def measure(folder, starts, judge, pulses, v, ref):
    raw_rows = {}
    stats = {}
    screens = {}
    for h in ROLES:
        rows = []
        keys = ref[h]["community"]
        cards = {k: [0] * 4 for k in keys}
        later = Counter()
        for s in starts:
            (g,) = read(folder / f"{h}-{s}.gz")
            row = wake_report.trace(g, judge, pulses[h], v)
            receipt = judge.evaluate(g)
            view = details(g, receipt, bool(row["high"]), v)
            if g["won"]:
                for k, vals in braid_report.acquisition(g, receipt, keys).items():
                    cards[k] = [a + b for a, b in zip(vals, cards[k], strict=True)]
                late = [p for battle in view["later"] for p in battle]
                successes = sum(p[-1] for p in late)
                later.update(
                    plays=len(late),
                    paid=successes,
                    any_paid=int(successes > 0),
                    any_play=int(bool(late)),
                    weak_only=int(0 < receipt["observed_gap"] < 1),
                    charged=int(receipt["gap_cost"] > 0),
                    both_growth=int(all(f["hits"] for f in receipt["growth_flow"])),
                )
            screens[h, s] = view
            rows.append(row)
        raw_rows[h] = rows
        stats[h] = wake_report.report(rows, keys)
        stats[h]["held_played_both_core"] = cards
        stats[h]["follow"] = later
    stats["overall"] = wake_report.report([r for h in ROLES for r in raw_rows[h]], [])
    return raw_rows, stats, screens


def crossover(data, views):
    panel = []
    records = []
    labels = ("binary", "build", "combat", "cohort")
    for i, s in enumerate(cohort_audit.CROSS):
        if s != DEV[i]:
            raise ValueError("nonmatching seed order")
        pairs = []
        for h in ROLES:
            rows = [data[k][h][i] for k in labels]
            pairs.append([[x["wins"], x["high"], x["reward"]] for x in rows])
            records.append(
                {
                    "hero": h,
                    "seed": str(s),
                    "results": {k: views[k][h, s] for k in labels},
                }
            )
        panel.append(pairs)
    stats = {
        k: {
            j: sum(data[k][h][i][j] for h in ROLES for i in range(len(panel)))
            for j in ("wins", "high", "reward")
        }
        for k in labels
    }
    return records, {
        "starts": len(panel) * len(ROLES),
        "stats": stats,
        "interaction": cohort_audit.interaction(panel),
    }


def main():
    rm.load()
    judge = CohortRewardModel()
    pulses = {h: Pulse(h) for h in ROLES}
    v = load_vocab()
    ref = json.loads(braid_report.OUT.read_text())["baseline"]
    rows, stats, views = {}, {}, {}
    trials = {label: cohort_fit.validate(label) for label in cohort_fit.LABELS}
    for label in (*cohort_fit.LABELS, *cohort_audit.SWAPS):
        natural = label in trials
        where = cohort_fit.check_eval(label) if natural else cohort_audit.check(label)
        starts = DEV if natural else cohort_audit.CROSS
        rows[label], stats[label], views[label] = measure(
            where, starts, judge, pulses, v, ref
        )
        print(
            label,
            stats[label]["overall"]["wins"],
            stats[label]["overall"]["high"],
            flush=True,
        )
    screens = [
        {"hero": h, "seed": str(s), "results": {k: views[k][h, s] for k in trials}}
        for h in ROLES
        for s in DEV
    ]
    panel, swaps = crossover(rows, views)
    examples = {}
    for tag in CASES:
        g = source(tag)
        r = judge.evaluate(g)
        if json.loads(json.dumps(r)) != source(tag + "-receipt"):
            raise ValueError("unmatched receipt")
        examples[tag] = details(g, r, None, v)
    payload = json.dumps(
        {"games": screens, "swaps": panel, "examples": examples},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    (ROOT / "review.html").write_text(
        Path("cohort_review.html").read_text().replace("__DATA__", payload)
    )
    report = {
        "dev": [DEV.start, DEV.stop],
        "results": {k: stats[k] for k in trials},
        "paired": paired({"binary": rows["binary"], "rise": rows["cohort"]}),
        "baseline": ref,
        "swaps": swaps,
        "actors": {k: x["actors"] for k, x in trials.items()},
        "training": source("payments")["counts"],
        "signal": trials["cohort"]["signal"],
        "updates": {
            k: {j: x[j] for j in ("path", "delta", "solve")} for k, x in trials.items()
        },
        "judge": digest(rm.PACKAGE),
        "sources": {
            f: digest(Path(f))
            for f in (
                "cohort_report.py",
                "cohort_fit.py",
                "cohort_rewards.py",
                "cohort_audit.py",
                "cohort_signals.py",
                "cohort_late.py",
                "joyrm/cohort.py",
                "cohort_review.html",
                "joyrm/braid.py",
                "braid_report.py",
            )
        },
    }
    for k in (
        "previous",
        "late",
        "signals",
        "alignment",
        "choices",
        "probe",
        "context",
        "skip",
    ):
        report["menus" if k == "choices" else k] = source(k)
    # The public summary reserves "choices" for private decision records.
    audit = report["alignment"]
    audit["options"] = audit.pop("choices")
    for k, t in trials.items():
        key = "rules" if k == "cohort" else k
        if {
            report["menus"]["weights"][key],
            report["probe"]["actors"][key],
            report["context"][key]["actor"],
            report["skip"][key]["actor"],
        } != {t["actors"][-1]}:
            raise ValueError("incorrect diagnostic actor")
        for name_key, item in report["skip"][key]["observed"].items():
            value = report["context"][key]["observed"][name_key]
            if value["crosses"] != item["pairs"] or any(
                abs(a - b) > 1e-5
                for a, b in zip(item["mean"], value["margin_vs_skip"], strict=True)
            ):
                raise ValueError("different contexts for skip sensitivity")
    write(OUT, report)
    print(report["paired"], swaps, flush=True)


if __name__ == "__main__":
    main()
