"""Count actual victory signals over the whole self-play ancestry, including forks."""

import json
from pathlib import Path

from g26_eval import encode
from g56_policy import MID
from g61_policy import END, FIRST, PLANS, info
from g61_stages import validate
from v8_collect import digest


def segment(stage, arm, first, end, phase):
    file = Path(f"runs/g{stage}/{arm}/train.jsonl")
    items = list(map(json.loads, file.read_text().splitlines()))
    if stage == 56:
        items = items[:MID]
    totals = {
        "primary": 0,
        "primary_wins": 0,
        "fork_actions": 0,
        "fork_wins": 0,
        "updates": 0,
    }
    for i, r in zip(range(first + 1, end + 1), items, strict=True):
        if r["step"] != i or r.get("phase", "joint") != phase:
            raise ValueError("incorrect phase")
        won = sum(u["won"] for u in r["cells"].values()) if "cells" in r else r["won"]
        branches = r.get("counts", {}).get("branch_wins", r["winning_options"])
        if r["winning_options"] != (0 if phase == "pre" else branches):
            raise ValueError("wrong mask")
        totals["primary"] += 32
        totals["primary_wins"] += won
        totals["fork_actions"] += r["options"]
        totals["fork_wins"] += branches
        totals["updates"] += r["steps"]
    return {"phase": phase, "file": digest(file), "totals": totals}


def main():
    for arm in PLANS:
        info(arm)
    validate()
    s = {"pre": segment(56, "wide", 0, MID, "pre")}
    chains = {
        "strict": ["pre"],
        "victory": [],
        "ppo": ["pre"],
        "flat": ["pre"],
        "value": ["pre"],
    }
    for arm, chain in chains.items():
        key = arm if arm in ("victory", "strict") else "course"
        phase = "win" if arm == "victory" else "joint"
        for stage, kind, start, end in (
            (57, key, 0 if key == "victory" else MID, 128),
            (59, key, 128, 192),
            (60, "victory" if key == "victory" else "joint", 192, FIRST),
            (61, arm, 192 if key == "strict" else FIRST, END),
        ):
            if key == "strict" and stage == 60:
                continue
            part = f"{stage}_{kind}"
            if part not in s:
                s[part] = segment(stage, kind, start, end, phase)
            chain.append(part)
    out = {
        "code": digest(Path(__file__)),
        "segments": s,
        "lineages": chains,
        "post_pre": {},
    }
    for arm, chain in chains.items():
        total = {
            k: sum(s[t]["totals"][k] for t in chain if t != "pre")
            for k in s["pre"]["totals"]
        }
        if total["primary"] != 32 * (END - (MID if "pre" in chain else 0)):
            raise ValueError("wrong budget")
        out["post_pre"][arm] = total
        print(arm, total, flush=True)
    Path("results/graph61-exposure.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
