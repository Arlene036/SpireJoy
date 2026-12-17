"""Diagnostic for conflating co-occurrence with attributed effects. No learning."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit_turns(events):
    """Only credit resource events inside a directly matched automatic play."""
    turns = defaultdict(set)
    pending = set()
    stack = []
    last = 0
    if not events or events[0][1][3][0] != "begin":
        raise ValueError("Missing encounter start")
    for i, (idx, (turn, _, _, event)) in enumerate(events):
        if idx != i:
            raise ValueError("Event stream has gaps")
        tag = event[0]
        if turn == 0 and (not last or tag == "power"):
            continue
        if turn < last or tag == "begin":
            raise ValueError("Unexpected reset")
        if turn != last:
            if stack:
                raise ValueError("Unclosed effect at turn boundary")
            last = turn
            pending.clear()
        seen = turns[turn]
        if tag in {"discard", "play", "draw", "burn", "gen"} and event[1] <= 0:
            raise ValueError("Missing instance ID")
        if tag == "discard":
            seen.add("discard")
            pending.add(event[1])
        elif tag in {"draw", "burn", "gen"}:
            pending.discard(event[1])
        elif tag == "play":
            linked = event[3] and event[1] in pending
            if linked:
                seen.add("match")
            pending.discard(event[1])
            stack.append((event[1], linked))
        elif tag == "finish" and (not stack or stack.pop()[0] != event[1]):
            raise ValueError("Mismatched play")
        if (tag == "gain" and event[1] > 0) or (tag == "draw" and not event[3]):
            seen.add("resource")
            if stack and stack[-1][1]:
                seen.add("return")
    if stack:
        raise ValueError("Unfinished play")
    counts = Counter(turns=len(turns))
    for marks in turns.values():
        for key in ("discard", "match", "return"):
            counts[key] += int(key in marks)
        counts["cooccur"] += int({"discard", "resource"} <= marks)
    return counts


def probe(folder, n):
    config = json.loads((folder / "config.json").read_bytes())
    if config[0] != "cal" or not 0 < n <= len(config[-1]):
        raise ValueError("Requires calibration games in manifest order")
    for role in ("Ironclad", "Silent"):
        totals = Counter()
        for start in config[-1][:n]:
            with gzip.open(folder / f"{role}-{start}.gz") as f:
                (game,) = map(json.loads, f)
            if not game["won"]:
                continue
            if len(game["bosses"]) != 2:
                raise ValueError("Incomplete A10 win")
            totals["wins"] += 1
            for encounter in game["bosses"].values():
                totals["fights"] += 1
                totals.update(audit_turns(encounter["events"]))
        print(role, dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runs/v9/cal"))
    parser.add_argument("--n", type=int, default=32)
    args = parser.parse_args()
    probe(args.folder, args.n)
