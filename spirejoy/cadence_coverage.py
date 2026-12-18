"""Compare paid windows with stricter observations after exhaust. Read-only replay."""

from collections import Counter, defaultdict
from statistics import mean

from cadence_rewards import ROOT, load
from joyrm.cadence import CadenceRewardModel
from junction_data import write
from mesh_loop import inspect
from mesh_observe import strip
from mesh_replay import traces


def classify(f, audit):
    """Match by play index within one boss, never by the card name."""
    redraw = f["redraw"]
    relay = f["relay"]
    chosen = (
        set(redraw.get("nodes", [])) if redraw["score"] >= relay["score"] else set()
    )
    small = {a["play"] for a in audit["returns"] if a["extra"]}
    after = {a["play"] for a in audit["conversion"]["paid"] if a["extra"]}
    return {
        "fights": 1,
        "flow": max(redraw["score"], relay["score"]) > 0,
        "redraw": bool(chosen),
        "after_burn": bool(chosen & after),
        "small": bool(audit["at_eight"]),
        "cycle": bool(small),
        "captured": bool(chosen & small),
        "sustained": audit["sustained"],
    }


def main():
    table = load()
    populations = defaultdict(Counter)
    evidence = defaultdict(list)
    indices = Counter()
    judge = CadenceRewardModel()
    for split, key, _, training, g in traces():
        if not training:
            continue
        role = key.split("-")[0]
        if split == "extra":
            split = "original"
        expected = table[split][key][indices[split, key]]
        indices[split, key] += 1
        if not g["won"]:
            if expected != 0:
                raise ValueError("unmatched loss")
            continue
        r = judge.evaluate(strip(g))
        if expected != r["reward"]:
            raise ValueError("observer changed the label")
        for b, f in zip(g["bosses"].values(), r["rhythm"], strict=True):
            audit = inspect(b)
            row = classify(f, audit)
            populations[role].update(row)
            score = max(f["redraw"]["score"], f["relay"]["score"])
            evidence[role, "small" if row["small"] else "other"].append(score)
            if row["flow"]:
                evidence[role, "last_pool"].append(audit["last"]["pool"])
    if indices != {
        (s, k): len(col) for s, rows in table.items() for k, col in rows.items()
    }:
        raise ValueError("missing or extra training labels")
    report = {h: dict(c) for h, c in populations.items()}
    for (role, tag), values in evidence.items():
        report[role]["mean_" + tag] = mean(values)
    print(report)
    write(ROOT / "coverage.json", report)


if __name__ == "__main__":
    main()
