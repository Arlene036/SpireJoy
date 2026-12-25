"""Post-evaluation exposure to every selected card name in the final two bosses.

No attempt to infer playability, trace an acquisition across copies or infer
that playing a card was optimal. Count repeated draws, but restrict units to
the original instance interval. Never imported by training.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from effect_rules import load_vocab
from g21_collect import read, write
from g23_run import FOLDER, MAIN, OUT, ROLES, TEST, prepare


def exposure(b, keys):
    lo, n = b["original"]
    events = defaultdict(Counter)
    for _, (turn, _, _, event) in b["events"]:
        kind = event[0]
        if kind not in ("draw", "play", "discard") or event[1] not in range(lo, lo + n):
            continue
        name = event[2].removesuffix("_CARD")
        if name in keys:
            events[name][kind] += 1
            if kind == "play" and event[3]:
                events[name]["automatic"] += 1
    return events


def evaluate(actor, hero, reference, vocab, examples):
    totals = defaultdict(Counter)
    for s in TEST:
        (g,) = read(FOLDER / actor / f"{hero}-{s}.gz")
        selected = Counter()
        for _, _, opts, p, _ in g["picks"]:
            k, v = opts[p]
            if k == 17:
                selected[vocab[v][1].removesuffix("_CARD")] += 1
        for key in selected:
            totals[key].update(runs=1, selected=selected[key], wins=int(g["won"]))
        if not g["won"]:
            continue
        held = {name.removesuffix("_CARD") for name, _ in g["deck"]} & selected.keys()
        for name in held:
            totals[name]["in_final"] += 1
        if len(g["bosses"]) != 2:
            raise ValueError("incomplete bosses")
        seen = set()
        for b in g["bosses"].values():
            receipt = exposure(b, held)
            for name in held:
                v = receipt[name]
                totals[name].update(v)
                totals[name].update(
                    fights=1,
                    drawn_in=int(bool(v["draw"])),
                    played_in=int(bool(v["play"])),
                )
                if v["play"]:
                    seen.add(name)
        for name in seen:
            totals[name]["played_wins"] += 1
        if actor == "guide" and hero == "Silent" and "MASTER_PLANNER" in selected:
            from v2_blind import deck

            examples.append(
                {
                    "opening": s,
                    "cards": deck(g["deck"]),
                    "size": len(g["deck"]),
                    "battles": [
                        {
                            "boss": b["boss"],
                            "events": [
                                [t, e[0], e[1]]
                                for _, (t, _, _, e) in b["events"]
                                if e[0] in ("play", "draw", "discard")
                                and e[2] == "MASTER_PLANNER"
                            ],
                        }
                        for b in g["bosses"].values()
                    ],
                }
            )
    for name, (taken, _) in reference["picks"].items():
        if totals[name]["selected"] != taken:
            raise ValueError(("exposure mismatch", name, hero))
    return totals


def main():
    source = json.loads(Path("results/graph23.json").read_text())
    examples = []
    vocab = load_vocab()
    result = {}
    for actor in MAIN:
        if source["locks"][actor] != prepare(actor):
            raise ValueError("stale evaluation")
        result[actor] = {
            h: evaluate(actor, h, source["cells"][actor][h], vocab, examples)
            for h in ROLES
        }
    write(Path("results/graph23-usage.json"), result)
    write(OUT / "planner.json", examples)


if __name__ == "__main__":
    main()
