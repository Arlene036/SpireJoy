"""Post hoc diagnostics of acquired vs in-combat sources. Never imported by training."""

import json
from collections import Counter
from pathlib import Path

from g14_cycle import cycle
from g31_cycles import detail
from g34_design import ARMS
from g34_eval import POLICIES, STREAM, collect, encode, read, review

OBSERVED = {"MASTER_PLANNER": "planner_installs", "CORROSIVE_WAVE": "wave_installs"}


def origin(b, card):
    first, n = b["original"]
    linked = range(first, first + n)
    played = [
        e[1] for _, (_, _, _, e) in b["events"] if e[0] == "play" and e[2] == card
    ]
    if not played:
        return "unobserved"
    if all(i in linked for i in played):
        return "original"
    if all(i not in linked for i in played):
        return "outside"
    return "mixed"


def inspect(k, summary, *, reader=read, policies=POLICIES):
    report = {}
    d = reader("pre" if k == "win" and summary["win_equal_pre"] else k)
    for card, field in OBSERVED.items():
        counts = Counter()
        cases = Counter()
        for r in d["Silent"]:
            if not r["review"].get(field):
                continue
            g = collect(policies[k], "Silent", r["opening"], STREAM)[1]
            if review(g) != r["review"] or g["picks"] != r["picks"]:
                raise ValueError("wrong repeat")
            observed = set()
            for b in g["bosses"].values():
                n = review({"bosses": {"only": b}})[field]
                if n:
                    label = origin(b, card)
                    counts[label] += n
                    observed.add(label)
            cases.update(observed)
            cases["in_final_list"] += int(any(name == card for name, _ in g["deck"]))
            cases["total"] += 1
        if sum(counts.values()) != summary["cells"][k]["Silent"]["review"].get(
            field, 0
        ):
            raise ValueError("missing effect")
        report[card] = {"events": counts, "runs": cases}
    short = Counter()
    for r in d["Ironclad"]:
        if not r["audit"].get("compressed"):
            continue
        g = collect(policies[k], "Ironclad", r["opening"], STREAM)[1]
        if g["picks"] != r["picks"]:
            raise ValueError("different build")
        for b in g["bosses"].values():
            if cycle(b)["compressed"]:
                short.update(detail(b)[0])
    if short["short"] != summary["cells"][k]["Ironclad"]["audit"].get("compressed", 0):
        raise ValueError("wrong number of short pools")
    report["short"] = short
    return report


if __name__ == "__main__":
    s = json.loads(Path("results/graph34.json").read_text())
    result = {}
    for arm in ARMS:
        result[arm] = inspect(arm, s)
        print(arm, result[arm], flush=True)
    Path("results/graph34-sources.json").write_text(encode(result) + "\n")
