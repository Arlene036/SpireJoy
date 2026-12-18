"""Read-only test of what the score can see in frozen, unbranched boss records.

Zeroing status amounts in an archived log leaves every later event intact.
This checks sensitivity of the scorer, never causal in-game power effects.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ACTOR, PANEL, ROLES, digest, read, weights
from v9_score import raw


def audit(boss):
    censored = []
    stack = []
    # Index by event position to distinguish repeated plays of one instance.
    earlier = defaultdict(set)
    stats = Counter(fights=1)
    for idx, (t, energy, shield, event) in boss["events"]:
        tag = event[0]
        if tag == "play":
            stack.append((idx, event[1]))
        elif tag == "finish":
            if not stack or stack.pop()[1] != event[1]:
                raise ValueError("invalid play boundary")
        elif tag == "power" and t > 0:
            _, kind, amount, target_player = event
            if amount:
                stats["nonzero_status_events"] += 1
                stats["after_turn8"] += int(t > 8)
                stats["outside_play"] += int(not stack)
                if stack and target_player and amount > 0:
                    earlier[kind].add(stack[-1][0])
            event = [tag, kind, 0, target_player]
        elif tag == "flash" and t > 0:
            stats["flashes"] += 1
            # Type overlap is descriptive. The current log has no origin ID
            # or owner for this event. Do not attribute a benefit to a card.
            closed = earlier[event[1]].difference(position for position, _ in stack)
            if closed:
                stats["flashes_after_closed_same_kind"] += 1
                stats["multiple_earlier_scopes"] += int(len(closed) > 1)
        censored.append((idx, (t, energy, shield, event)))
    if stack:
        raise ValueError("incomplete play")
    changed = dict(boss, events=censored)
    stats["with_nonzero_status"] = int(stats["nonzero_status_events"] > 0)
    stats["with_later_flash"] = int(stats["flashes_after_closed_same_kind"] > 0)
    for k, name in [(8, "eight"), (None, "full")]:
        stats[name + "_raw_changed"] = int(
            raw(boss, k, detail=True) != raw(changed, k, detail=True)
        )
    return stats


def run(root, version):
    from v95_repeat import NEW

    if not (root / "usage.complete").is_file():
        raise ValueError("require a frozen evaluation")
    result = {role: Counter() for role in ROLES}
    if len(set(PANEL) | set(NEW)) != 96:
        raise ValueError("unexpected validation panel")
    sig = list(map(digest, weights(root / "V9")))
    if sig != json.loads((root / "V9/summary.json").read_text())["actors"]:
        raise ValueError("changed policy")
    for folder, seeds in [(root / "eval", PANEL), (root / "repeat" / version, NEW)]:
        expected = ["eval", digest(ACTOR), *sig, list(seeds)]
        if json.loads((folder / "config.json").read_text()) != expected:
            raise ValueError("evaluation manifest mismatch")
        for role, counts in result.items():
            for s in seeds:
                (game,) = read(folder / f"{role}-{s}.gz")
                if "fork" in game or "explore" in game or game["start"]:
                    raise ValueError("expected a natural game")
                counts["starts"] += 1
                if not game["won"]:
                    continue
                if len(game["bosses"]) != 2:
                    raise ValueError("missing boss")
                counts["wins"] += 1
                for boss in game["bosses"].values():
                    counts.update(audit(boss))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("version")
    args = cli.parse_args()
    print(json.dumps(run(args.directory, args.version), indent=2))
