"""Score the share of turns with a connected, settled resource chain."""

import json
from collections import Counter
from pathlib import Path

from v9_collect import ROOT, read
from v9_score import DIMS, raw, score
from v918_collect import OUT as EXTRA
from v918_collect import ROLLS, spec
from v923_effect import evidence
from v924_curve import smooth
from v927_blend import blend

OUT = Path("runs/v931")


def connected_ids(boss, trace):
    """Identify turns where A enabled B and B enabled a settled C."""
    events = boss["events"]
    nodes, parents = trace["nodes"], trace["parents"]
    turns = set()
    for outcome, end, amount in trace["ledger"]:
        turn = events[end][1][0]
        if turn < 1 or amount <= 0 or events[outcome][1][0] != turn:
            continue
        for mid in parents[end]:
            if events[mid][1][0] != turn:
                continue
            for start in parents[mid]:
                if (
                    events[start][1][0] == turn
                    and len({nodes[start], nodes[mid], nodes[end]}) == 3
                ):
                    turns.add(turn)
    return turns


def connected_turns(boss, trace):
    return len(connected_ids(boss, trace))


def measure(game, table, role, counts=None):
    """Return both the frozen blended score and the connected-turn treatment."""
    counts = Counter() if counts is None else counts
    counts["runs"] += 1
    if not game["won"]:
        return 0.0, 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("both boss scores required")
    before, after = 0.0, 0.0
    for boss in game["bosses"].values():
        trace = raw(boss, k=None, detail=True)
        dims = score([trace], table, role)["best"]
        base = blend([dims[k] for k in DIMS])
        control = smooth(base, evidence(boss, trace)["peak"])
        n = connected_turns(boss, trace)
        turns = max(1, trace["turns"])
        if n > turns:
            raise ValueError("impossible turn count")
        share = n / turns
        trial = 0.75 * control + 0.25 * min(1.0, 4 * share)
        counts.update(
            encounters=1,
            turns=turns,
            connected_turns=n,
            connected_share_sum=share,
            connected=int(n > 0),
            capped=int(4 * n >= turns),
            repeated=int(n > 1),
            high=int(control >= 0.75),
            high_without_chain=int(control >= 0.75 and n == 0),
            high_without_repeat=int(control >= 0.75 and n < 2),
            with_link=int(dims["link"] > 0),
            link_without_chain=int(dims["link"] > 0 and n == 0),
            raised=int(trial > control),
        )
        before += control / 2
        after += trial / 2
    counts.update(wins=1, score_blend_sum=before, score_chain_sum=after)
    return before, after


def diagnostic(observe=measure):
    """Summarize only the training data. The two blocks share the parent."""
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {}
    for key in ("A", "B"):
        _, schedule = spec(key)
        for role, seed in schedule:
            group = result.setdefault(role, {})
            name = f"{role}-{seed}.gz"
            for folder, label in (
                (ROLLS / key / "train", "first"),
                (EXTRA / key, "second"),
            ):
                parent, *suffixes = read(folder / name)
                if label == "first":
                    observe(parent, table, role, group.setdefault("parents", Counter()))
                for game in suffixes:
                    observe(game, table, role, group.setdefault(label, Counter()))
    return result


if __name__ == "__main__":
    print(json.dumps(diagnostic(), indent=2, allow_nan=False))
