"""Out-of-training tests for reuse, inert copies and within-turn continuation."""

import json
from collections import Counter
from statistics import mean

import judge_audit
import proof_audit
from joyrm.evidence import reuse_only
from joyrm.realized import RealizedRewardModel, timeline
from joyrm.reuse import ReuseRewardModel
from joyrm.review import alignment

FIELDS = (
    "both_paid",
    "capped",
    "v2_high",
    "v2_joy_win",
    "discard_return",
    "discard_continue",
    "return_spent",
)


def chains(boss):
    """Exact discarded UID, then payoff, then an observable subsequent play.

    A subsequent action alone need not use the new resources. Track spending
    of returned energy separately, using the frozen FIFO approximation.
    """
    _, plays = timeline(boss)
    observed = set()
    for a in plays.values():
        parent = plays.get(a.source)
        if not parent or not (a.drawn() or a.seen("gain")):
            continue
        if not any(
            i < j < a.i and not d[3] and e[1] == a.uid
            for i, d in parent.events["draw"]
            for j, e in parent.events["discard"]
        ):
            continue
        observed.add("discard_return")
        for q in plays.values():
            if q.turn != a.turn or q.i <= a.end or q.auto or not q.outcome():
                continue
            observed.add("discard_continue")
            if a.i in q.funds:
                observed.add("return_spent")
    return observed


def metrics(g, s, ref):
    if not g["won"]:
        return dict.fromkeys(FIELDS, 0)
    seen = set().union(*(chains(b) for b in g["bosses"].values()))
    return {
        "both_paid": int(bool(s["credited"]) and all(s["matches"][0]["proofs"])),
        "capped": int(s["realized"] == 1),
        "v2_high": int(ref["joy"] >= 0.7),
        "v2_joy_win": ref["joy"],
        **{key: int(key in seen) for key in FIELDS[4:]},
    }


def summary(pairs, old=None):
    model = ReuseRewardModel()
    prior = RealizedRewardModel()
    if old is None:
        old = [(g, prior.evaluate(g)) for g, _ in pairs]
    result = judge_audit.summary(pairs)
    # Recheck all play indices on the shared evidence layer.
    result["v2"] = proof_audit.summary(old)
    wins = []
    checks = Counter()
    aligned = []
    for (g, s), (_, ref) in zip(pairs, old, strict=True):
        if not g["won"]:
            if s["reward"]:
                raise ValueError("payout for loss")
            continue
        wins.append(s)
        if s["joy"] >= 0.7:
            link = alignment(g, s)
            aligned.append(link["share"])
            checks["high_without_shared_result"] += link["shared"] == 0
        if s["realized"] != reuse_only(ref) or s["combat"] != ref["combat"]:
            raise ValueError("frozen rule mismatch")
        if s["joy"] != (s["combat"] + s["realized"]) / 2:
            raise ValueError("incorrect payment")
        # Every exact copy duplicated, holding the terminal evidence fixed.
        edit = dict(g, deck=g["deck"] * 2)
        copied = model.evaluate(edit)
        checks["tested"] += 1
        checks["v2_increased"] += prior(edit) > ref["reward"] + 1e-9
        checks["v3_changed"] += any(
            copied[k] != s[k] for k in ("credited", "realized", "joy", "reward")
        )
        checks["high_gained"] += s["joy"] >= 0.7 > ref["joy"]
        checks["high_lost"] += ref["joy"] >= 0.7 > s["joy"]
        checks["full_credit"] += s["realized"] == 1
        checks["high_one_fight"] += s["joy"] >= 0.7 and not all(
            s["matches"][0]["proofs"]
        )
    if checks["v3_changed"]:
        raise ValueError("payment changed for idle duplicates")
    if wins:
        result["mean_shared_high"] = mean(aligned) if aligned else None
        result["mean"]["realized"] = mean(s["realized"] for s in wins)
        result.update(
            tests=checks,
            positive_build=sum(s["build"] > 0 for s in wins),
            evidence=sum(s["realized"] > 0 for s in wins),
            two_fights=sum(
                bool(s["credited"]) and all(s["matches"][0]["proofs"]) for s in wins
            ),
            credited=Counter(s["credited"] or "none" for s in wins),
            linked=result["v2"]["linked"],
            available=result["v2"]["available"],
        )
    return result


def pairing_check(pairs):
    """Rotate decks among same-policy, same-character wins, keeping both fights.

    A deliberately wrong pairing can still have the same cards. This is a
    specificity diagnostic. No simulated histories or payments are changed.
    """
    wins = [(g, s) for g, s in pairs if g["won"]]
    if len(wins) < 2:
        return {"tested": 0}
    m = ReuseRewardModel()
    shift = len(wins) // 2
    counts = Counter()
    observed, shuffled = [], []
    collisions = Counter()
    for i, (g, s) in enumerate(wins):
        d = wins[(i + shift) % len(wins)][0]["deck"]
        other = m.evaluate(dict(g, deck=d))
        if other["combat"] != s["combat"]:
            raise ValueError("combat score changed")
        observed.append(s["realized"])
        shuffled.append(other["realized"])
        counts["tested"] += 1
        counts["coincident"] += other["realized"] > 0
        if other["credited"]:
            collisions[other["credited"]] += 1
        counts["same_credit"] += other["realized"] == s["realized"] > 0
        counts["raised"] += other["realized"] > s["realized"]
        counts["high"] += other["joy"] >= 0.7
        counts["alternatives"] += sum(p["credit"] > 0 for p in s["matches"]) > 1
    return {
        **counts,
        "actual": mean(observed),
        "swapped": mean(shuffled),
        "collisions": collisions,
    }


def observe(start, values, role, logs):
    model, prior = ReuseRewardModel(), RealizedRewardModel()
    pairs, old = [], []
    for row, game in zip(start, logs, strict=True):
        receipt, ref = model.evaluate(game), prior.evaluate(game)
        pairs.append((game, receipt))
        old.append((game, ref))
        if row["win"] != game["won"]:
            raise ValueError("mismatched panel")
        for key in ("build", "realized", "combat", "joy"):
            row[key + "_win"] = receipt[key] if game["won"] else 0.0
        row["payout"] = receipt["reward"]
        row["marked"] = int(game["won"] and receipt["joy"] >= 0.7)
        row.update(metrics(game, receipt, ref))
    values["reward_model"] = summary(pairs, old)
    values["swapped"] = pairing_check(pairs)
    values["continuation"] = {k: sum(r[k] for r in start) for k in FIELDS[4:]}


def held():
    return judge_audit.held(ReuseRewardModel(), summary)


if __name__ == "__main__":
    print(json.dumps(held(), indent=2, sort_keys=True))
