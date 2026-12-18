"""JoyRM 4. Attribute lasting growth and inspect isolated cards conservatively."""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from importlib.resources import as_file, files
from pathlib import Path

from joyrm import MODEL
from joyrm.realized import candidates as profiles
from joyrm.realized import timeline
from joyrm.reuse import ReuseRewardModel

GROWTH_WEIGHT = 0.15
GAP_WEIGHT = 0.08
TURN_LIMIT = 6
STRENGTH_CAP = 10


def closing_index(events):
    # The observer can attach setup effects of the NEXT encounter before
    # its begin marker. Those events have round zero, including the reset.
    return next(i for i in reversed(range(len(events))) if events[i][1][0] > 0)


def growth(boss, plays):
    """Credit net Strength retained through late combat and two distinct hit turns."""
    events = boss["events"]
    strength = boss.get("strength")
    start = boss.get("opening_index")
    if (
        type(start) is not int
        or not 0 <= start < len(events)
        or not isinstance(strength, list)
        or len(strength) != len(events)
        or any(type(p) is not int for p in strength)
        or any(i != n for n, (i, _) in enumerate(events))
        or any(i <= start and not p.auto for i, p in plays.items())
    ):
        raise ValueError("missing or misaligned player strength snapshots")
    opened = strength[start]
    closing = closing_index(events)
    if closing < start:
        raise ValueError("opening after combat")
    end = strength[closing]
    # Require a hit within a player play, not enemy events or passive damage.
    # Measure at both play start and impact so a subsequent gain cannot be backdated.
    peaks = defaultdict(int)
    for i, p in plays.items():
        if i <= start or not 1 <= p.turn <= TURN_LIMIT:
            continue
        for j, _ in p.events["hit"]:
            level = min(strength[i], strength[j]) - max(0, opened)
            peaks[p.turn] = max(peaks[p.turn], level)
    ranked = sorted(peaks.values(), reverse=True)
    supported = max(0, min(end - max(0, opened), ranked[1] if len(ranked) > 1 else 0))
    return {
        "opening": opened,
        "closing": end,
        "closing_index": closing,
        "net": end - opened,
        "hit_growth": [[t, p] for t, p in sorted(peaks.items()) if p > 0],
        "sustained": supported,
        "score": min(1, supported / STRENGTH_CAP),
    }


# General utility can support many builds. Even a single known function suffices.
UTILITY = {"guard", "draw", "energy", "discard", "burn", "strength"}


def inspect_deck(sheet, cards, eligible):
    """Hypotheses only. A legal side engine is allowed, including a mixed build."""
    connected = set()
    missing = defaultdict(list)
    for p in sheet["profiles"].values():
        if p["score"]:
            for partners in p["partners"].values():
                connected.update(partners)
    for m in sheet["matches"]:
        if m["potential"]:
            connected.add(m["anchor"])
        else:
            missing[m["anchor"]].append(m["family"])
    return [
        {"key": k, "incomplete": sorted(missing[k])}
        for k in sorted(cards)
        if k in eligible and not UTILITY.intersection(cards[k]) and k not in connected
    ]


def isolation(sheet, candidates, bosses, traces):
    """Unresolved off-axis draws can at most reduce the existing execution credit once."""
    seen = defaultdict(set)
    used = set()
    for j, (boss, (_, plays)) in enumerate(zip(bosses, traces, strict=True)):
        made = set()
        events = boss["events"]
        last = events[closing_index(events)][1][0]
        for _, (turn, _, _, event) in events:
            if event[0] == "gen":
                made.add(event[1])
            if event[0] == "draw" and 0 < turn < last and event[1] not in made:
                seen[event[2]].add((j + 1, turn))
            if event[0] == "play" and event[1] not in made:
                used.add(event[2])
        # End-of-turn cleanup alone is not an intentional use.
        for p in plays.values():
            for tag in ("burn", "discard"):
                used.update(a[2] for _, a in p.events[tag])
    for f in sheet["fights"]:
        for a, b, _ in f["links"]:
            used.update((a, b))
    stranded = []
    for c in candidates:
        k = c["key"]
        if k not in used and seen[k]:
            stranded.append({**c, "draws": [list(t) for t in sorted(seen[k])]})
    return stranded


class RiseRewardModel(ReuseRewardModel):
    version = "JoyRM/4"

    def __init__(self, model=MODEL):
        super().__init__(model)
        data = json.loads(Path(model).read_text())
        self.eligible = frozenset(
            data["reviewable"] if "reviewable" in data else reviewable()
        )

    def evaluate(self, game):
        result = super().evaluate(game)
        cards = defaultdict(set)
        for entry in game["deck"]:
            k, up = (entry, False) if isinstance(entry, str) else entry
            cards[k].update(self.catalog[k][int(up)])
        if "matches" not in result:
            result["matches"] = [
                {"family": name, "anchor": info["anchor"], "potential": info["score"]}
                for name, info in profiles(sorted(cards.items()), self.recipes)
            ]
        candidates = inspect_deck(result, cards, self.eligible)
        result.update(
            unresolved_roles={
                k: p["missing"] for k, p in result["profiles"].items() if p["missing"]
            },
            review_only=candidates,
        )
        if not game.get("won"):
            if "won" in game:
                result.update(joy=None, scaling=None, off_axis=None)
            return result
        bosses = list(game["bosses"].values())
        traces = [timeline(b) for b in bosses]
        detail = [
            growth(b, plays) for b, (_, plays) in zip(bosses, traces, strict=True)
        ]
        # Guard the old post-install test against expired Strength.
        for m in result["matches"]:
            if m["family"] != "scaling_hits":
                continue
            for rows, b, (_, plays) in zip(m["proofs"], bosses, traces, strict=True):
                s = b["strength"]
                floor = max(0, s[b["opening_index"]])
                rows[:] = [
                    r
                    for r in rows
                    if s[r["result_play"]] > floor
                    and sum(
                        s[i] > floor for i, _ in plays[r["result_play"]].events["hit"]
                    )
                    >= 2
                ]
            m["credit"] = m["gate"] = sum(min(2, len(f)) for f in m["proofs"]) / 4
        matches = result["matches"]
        matches.sort(key=lambda m: (-m["credit"], m["family"], m["anchor"]))
        p = matches[0]["credit"] if matches else 0.0
        stranded = isolation(result, candidates, bosses, traces)
        d = float(any(len(c["draws"]) >= 2 for c in stranded))
        s = sum(f["score"] for f in detail) / 2
        base = (p + result["combat"]) / 2
        bonus = GROWTH_WEIGHT * s * (1 - base)
        cost = GAP_WEIGHT * d * p
        j = base + bonus - cost
        result.update(
            previous_joy=result["joy"],
            realized=p,
            credited=matches[0]["family"] if p else None,
            growth=detail,
            scaling=s,
            stranded=stranded,
            off_axis=d,
            growth_bonus=bonus,
            gap_cost=cost,
            joy=j,
            reward=0.1 + 0.9 * j,
        )
        return result


def reviewable():
    # Same pinned public card features as the catalog. The packaged judge embeds the subset.
    from hashlib import sha256

    from judge_catalog import TSV

    if sha256(TSV.read_bytes()).hexdigest() != json.loads(MODEL.read_text())["prior"]:
        raise ValueError("changed static features")
    for line in TSV.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        _, kind, key, text = line.split("\t")
        flags = {
            pair.split("=")[0]
            for pair in text.split(",")
            if pair and float(pair.split("=")[1])
        }
        if (
            kind == "card"
            and flags.intersection({"TYPE_ATTACK", "TYPE_POWER"})
            and not flags.intersection(
                {
                    "RAR_BASIC",
                    "RAR_SPECIAL",
                    "KW_UNPLAYABLE",
                    "APPLIES_DEBUFF",
                    "BLOCK",
                    "DRAW",
                    "ENERGY",
                    "MISSING",
                }
            )
        ):
            yield key


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("input", nargs="?", default="-")
    cli.add_argument("--pretty", action="store_true")
    args = cli.parse_args()
    with as_file(files("joyrm").joinpath("model.json")) as path:
        judge = RiseRewardModel(path)
    stream = (
        sys.stdin
        if args.input == "-"
        else (gzip.open if args.input.endswith(".gz") else open)(
            args.input, "rt", encoding="utf-8"
        )
    )
    with stream:
        for line in stream:
            if line.strip():
                print(
                    json.dumps(
                        judge.evaluate(json.loads(line)),
                        allow_nan=False,
                        indent=2 if args.pretty else None,
                    )
                )


if __name__ == "__main__":
    main()
