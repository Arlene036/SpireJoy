"""Quantify overlapping, capped and marginal redraw evidence after freezing."""

import json
import math
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from v9_collect import ROLES, read
from v9_score import raw
from v931_chain import connected_ids, diagnostic
from v932_focus import save_once
from v934_reuse import OUT, returns


def marginal(length, chain, redraw):
    """Remove one redraw turn at a time. Saturation can hide every single deletion."""
    if length < 1 or any(t < 1 or t > length for t in chain | redraw):
        raise ValueError("invalid encounter duration")
    extra = len(redraw - chain)
    cap = min(length, 4 * (len(chain) + extra))
    base = min(length, 4 * len(chain))
    deletion = cap - min(length, 4 * max(0, len(chain) + extra - 1))
    return Counter(
        encounters=1,
        turns=length,
        connected_turns=len(chain),
        return_turns=len(redraw),
        overlap=len(redraw & chain),
        return_only_turns=extra,
        already_capped=extra if base == length else 0,
        independently_marginal=extra if deletion > 0 else 0,
        raised=int(cap > base),
        bonus_sum=(cap - base) / (8 * length),
    )


def observe(game, table, role, counts):
    counts["runs"] += 1
    if not game["won"]:
        return
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete boss trace")
    for boss in game["bosses"].values():
        trace = raw(boss, k=None, detail=True)
        chain = connected_ids(boss, trace)
        repeat = {boss["events"][i][1][0] for i in returns(boss, trace)}
        counts.update(marginal(trace["turns"], chain, repeat))


def verify(stats, ref):
    if any(
        stats[k] != ref[k]
        for k in (
            "runs",
            "encounters",
            "turns",
            "connected_turns",
            "return_turns",
            "return_only_turns",
            "raised",
        )
    ):
        raise ValueError("changed evidence counts")
    if not math.isclose(
        stats["bonus_sum"] / 2,
        ref["score_reuse_sum"] - ref["score_chain_sum"],
        abs_tol=1e-9,
    ):
        raise ValueError("bonus differs from actual training score")


def audit(trial):
    from v91_run import local_panel
    from v96_repeat import existing

    folder = Path(f"runs/v9{trial}")
    if not (folder / "diagnostics.complete").is_file():
        raise ValueError("incomplete evaluation")
    data = json.loads((folder / "reuse.json").read_text())["evaluation"]
    profile = json.loads((OUT / "profile.json").read_text())
    report = diagnostic(observe)
    for role in ROLES:
        for label, numbers in report[role].items():
            verify(numbers, profile[role][label])
    for version in (trial - 1, trial):
        root = Path(f"runs/v9{version}")
        model = root / "V9"
        label = f"V9.{version}"
        tasks = local_panel(model, root / "eval") + existing(
            root / "repeat" / label, model
        )
        for role in ROLES:
            totals = report[role][label] = Counter()
            seen = set()
            for r, seed, path in tasks:
                if r != role:
                    continue
                (game,) = read(path)
                if (
                    seed in seen
                    or game["start"]
                    or {"fork", "explore", "suffix_law"}.intersection(game)
                ):
                    raise ValueError("expected independent natural starts")
                seen.add(seed)
                observe(game, None, role, totals)
            verify(totals, data[role]["policies"][label])
    save_once(folder / "cap.json", report)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--trial", type=int, choices=(34, 35), required=True)
    audit(parser.parse_args().trial)
