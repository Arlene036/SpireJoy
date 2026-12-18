"""Out-of-sample receipt checks. No access from training or reward computation."""

import json
from collections import Counter
from statistics import mean

import judge_audit
from joyrm.evidence import reuse_only
from joyrm.realized import RealizedRewardModel, candidates, timeline


def passive_credit(rm, game, sheet, fights):
    """Measure unused identity inflation while holding all receipts fixed.

    Keep all copies of any identity that was played. This conservatively
    omits identities with no observed use in either boss fight. This is a
    structural challenge to the score, never a hypothetical replay.
    """
    seen = {a.key for _, plays in fights for a in plays.values() if not a.generated}
    cards = []
    for item in game["deck"]:
        key, up = (item, False) if isinstance(item, str) else item
        if key in seen:
            cards.append((key, frozenset(rm.catalog[key][int(up)])))
    gates = {(p["family"], p["anchor"]): p["gate"] for p in sheet["matches"]}
    support = max(
        (p["score"] * gates[k, p["anchor"]] for k, p in candidates(cards, rm.recipes)),
        default=0.0,
    )
    if support > sheet["realized"] + 1e-9:
        raise ValueError("unexpected increase from removal")
    return max(0.0, sheet["realized"] - support)


def duplicate_check(game, sheet, rm):
    """Counterfactual sensitivity of a fully witnessed profile to a spare copy.

    The log, identity and evidence weights stay unchanged. Duplicate the most useful partner of the
    credited profile and recompute all profiles. This tests an incentive, never an actual action.
    """
    if not sheet["credited"]:
        return None
    top = sheet["matches"][0]
    if top["gate"] != 1.0:
        return None
    family, anchor = top["family"], top["anchor"]
    recipe = rm.recipes[family]
    supply = set(recipe) - {next(iter(recipe))}
    roles = set().union(*(r.split("|") for r in supply))
    cards = []
    for item in game["deck"]:
        key, up = (item, False) if isinstance(item, str) else item
        cards.append((key, frozenset(rm.catalog[key][int(up)])))

    def same_profile(extra):
        rows = cards + [extra]
        return next(
            p["score"]
            for k, p in candidates(rows, {family: recipe})
            if p["anchor"] == anchor
        )

    eligible = [
        j for j, c in enumerate(cards) if c[0] != anchor and roles.intersection(c[1])
    ]
    extra = max(eligible, key=lambda j: same_profile(cards[j]))
    edit = dict(game, deck=[*game["deck"], game["deck"][extra]])
    after = rm.evaluate(edit)
    return after["realized"] - sheet["realized"], reuse_only(after) - reuse_only(sheet)


def check(game, sheet, rm):
    """Verify the named anchor, support and effect on every credited play."""
    if not 0 <= sheet["realized"] <= sheet["build"] <= 1:
        raise ValueError("credit outside structural limit")
    fights = [timeline(b) for b in game["bosses"].values()]
    for match in sheet["matches"]:
        if not match["credit"]:
            continue
        if not any(match["proofs"]):
            raise ValueError("credit without evidence")
        for proofs, (_, plays) in zip(match["proofs"], fights, strict=True):
            indices = set()
            for p in proofs:
                anchor = plays[p["anchor_play"]]
                partner = plays[p["partner_play"]]
                idx = p["result_play"]
                if (
                    anchor.generated
                    or partner.generated
                    or anchor.key != match["anchor"]
                    or partner.key != p["partner"]
                    or plays[idx].turn != p["turn"]
                    or idx in indices
                ):
                    raise ValueError("unmatched terminal score")
                indices.add(idx)
    # Independent video-inspired diagnostic. Separate repeated hits from
    # repeated damaging plays of the same identity, after energy reaches zero.
    repeats = multihit = False
    for seq, plays in fights:
        counts = Counter()
        for a in plays.values():
            if seq[a.i][1][1] == 0 and a.cost == 0 and a.seen("hit"):
                counts[(a.turn, a.key)] += 1
                multihit |= len(a.events["hit"]) >= 2
        repeats |= max(counts.values(), default=0) >= 2
    # Where does each candidate lose coverage? Diagnose timing separately
    # from the model, including a status still visible at the draw's finish.
    timing = set()
    for match in sheet["matches"]:
        if not match["potential"] or match["family"] != "draw_trigger":
            continue
        for seq, plays in fights:
            for a in plays.values():
                if a.key != match["anchor"] or a.generated:
                    continue
                timing.add("played")
                for q in plays.values():
                    if q.i <= a.end or not q.drawn():
                        continue
                    timing.add("later")
                    if q.turn == a.turn:
                        timing.add("same_turn")
                    finish = seq[q.end][1][3]
                    if len(finish) > 3 and any(
                        status[0] in {e[1] for _, e in a.events["power"] if e[3]}
                        for _, states in finish[3]
                        for status in states
                    ):
                        timing.add("observed_status")
    return repeats, multihit, timing, passive_credit(rm, game, sheet, fights)


def summary(pairs):
    result = judge_audit.summary(pairs)
    # Legacy presence refers to the strongest static anchor, not necessarily
    # the one that received credit.
    wins = [s for g, s in pairs if g["won"]]
    if not wins:
        return result
    rm = RealizedRewardModel()
    tests = [check(g, s, rm) for g, s in pairs if g["won"]]
    changes = [
        change
        for g, s in pairs
        if g["won"] and (change := duplicate_check(g, s, rm)) is not None
    ]
    actual = [x for x, _ in changes]
    result["spare"] = {
        "reuse_only_affected": sum(abs(b) > 1e-9 for _, b in changes),
        "full_gate": len(changes),
        "affected": sum(x > 1e-9 for x in actual),
        "mean_extra_reward": 0.45 * mean(actual) if changes else None,
        "max_extra_reward": 0.45 * max(actual, default=0),
    }
    result["mean"]["realized"] = mean(s["realized"] for s in wins)
    result.update(
        positive_build=sum(s["build"] > 0 for s in wins),
        evidence=sum(s["realized"] > 0 for s in wins),
        two_fights=sum(
            bool(s["credited"]) and all(s["matches"][0]["proofs"]) for s in wins
        ),
        old_high=sum(s["build"] + s["combat"] >= 1.4 for s in wins),
        old_high_no_match=sum(
            s["build"] + s["combat"] >= 1.4 and not s["credited"] for s in wins
        ),
        unplayed={
            "affected": sum(t[3] > 1e-9 for t in tests),
            "mean_credit_change": mean(t[3] for t in tests),
            "max_credit_change": max(t[3] for t in tests),
            "high_changed": sum(
                s["joy"] >= 0.7 and s["joy"] - t[3] / 2 < 0.7
                for s, t in zip(wins, tests, strict=True)
            ),
        },
        draw_timing=Counter(k for t in tests for k in t[2]),
        zero_replay=sum(t[0] for t in tests),
        zero_multihit=sum(t[1] for t in tests),
        zero_multihit_without_replay=sum(t[1] and not t[0] for t in tests),
        credited=Counter(s["credited"] or "none" for s in wins),
        available=Counter(
            k for s in wins for k, p in s["profiles"].items() if p["score"]
        ),
        linked=Counter(
            k for s in wins for k in {p["family"] for p in s["matches"] if p["credit"]}
        ),
    )
    return result


def observe(start, values, role, logs):
    rm = RealizedRewardModel()
    pairs = []
    for row, g in zip(start, logs, strict=True):
        receipt = rm.evaluate(g)
        pairs.append((g, receipt))
        if row["win"] != g["won"]:
            raise ValueError("mismatched panel")
        for key in ("build", "realized", "combat", "joy"):
            row[key + "_win"] = receipt[key] if g["won"] else 0.0
        row["payout"] = receipt["reward"]
        row["marked"] = int(g["won"] and receipt["joy"] >= 0.7)
    values["reward_model"] = summary(pairs)


def held():
    return judge_audit.held(RealizedRewardModel(), summary)


if __name__ == "__main__":
    print(json.dumps(held(), indent=2, sort_keys=True))
