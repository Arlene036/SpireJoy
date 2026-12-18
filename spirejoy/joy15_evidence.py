"""Feasibility review, never a training reward. Use the existing evaluation logs only."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from joy14_eval import PANELS, check
from joyrm.joy14 import Joy14RewardModel
from joyrm.realized import timeline
from joyrm.wake import thin
from mesh_observe import strip
from mesh_replay import traces
from pulse_reward import Pulse
from tandem_alignment import describe
from v9_collect import ROLES, read
from v9_score import raw
from wake_rewards import held

ROOT = Path("runs/joy15-review")


def links(b, f):
    """Count outcomes once, even when a hit has several resource providers.

    Restrict the diagnostic to same-turn paths into positive direct hits.
    Two distinct original instances can be on one path even if its last
    attack was generated. Never combine separate incoming branches as a pair.
    """
    events, plays = timeline(b)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    lo, n = b["original"]
    orig = range(lo, lo + n)
    # Require an actual discard, a nested automatic play and a gain, then
    # follow only the reconciled, spent portion into a same-turn outcome.
    refunds = {
        i
        for i, p in plays.items()
        if p.auto and p.source is not None and p.seen("gain")
    }
    spent = set()
    converted = set()
    providers = {}
    paired = set()
    for i, p in plays.items():
        before = set()
        if p.funds & refunds:
            spent.add(i)
        for q in graph["parents"][i]:
            if q not in providers or plays[q].turn != p.turn or plays[q].uid == p.uid:
                continue
            before.update(providers[q])
            if q in spent:
                spent.add(i)
            if q in paired:
                paired.add(i)
        if p.uid in orig and not p.generated:
            if before - {p.uid}:
                paired.add(i)
            before.add(p.uid)
        providers[i] = before

    hits = Counter()
    support = defaultdict(set)
    joint = 0
    all_hits = 0
    for j, i, amount in graph["ledger"]:
        t, _, _, a = events[j][1]
        if (
            i in spent
            and plays[i].turn == t
            and (a[0] == "incoming" or (a[0] == "hit" and a[5][0] == "self"))
        ):
            converted.add(j)
        if a[0] != "hit" or a[5][0] != "self" or i not in plays or plays[i].turn != t:
            continue
        uid = plays[i].uid
        hits[uid] += amount
        all_hits += amount
        if i in paired:
            joint += amount
        for source in providers[i] - {uid}:
            support[source].add(t)
    if all_hits != f["flow"]["direct"] or not (0 <= joint <= f["damage"]):
        raise ValueError("unreconciled direct damage")
    indirect = [turns for uid, turns in support.items() if uid not in hits]
    counts = Counter(
        fights=1,
        active_zero_direct=bool(indirect),
        repeated_zero_direct=any(len(turns) > 1 for turns in indirect),
        first_after_three=any(min(turns) > 3 for turns in indirect),
        paired_output=joint > 0,
        later_generation=f["flow"]["passive_hits"] > 0,
        indirect_auto=f["flow"]["via"] > 0,
        discard_refund=bool(refunds),
        discard_refund_spent=bool(spent),
        discard_refund_converted=bool(converted),
        compression_proxy=f["compression_score"] > 0,
        assisted_strength=f["flow"]["assisted"] > 0,
    )
    return counts, joint / f["damage"]


def scores(q, event):
    """The bottom/top are bounds over S in [0,1], never missing-data defaults."""
    x = q["output"]
    y = q["engine"]
    r = q["realization"]
    base = (
        0.5 * (0.3 * x + 0.25 * y + 0.20 * r)
        + 0.25 * (q["conversion"] + q["reuse"])
        + q["bonus"]
    )

    def candidate(s):
        return min(1, base + 0.125 * s)

    if (
        not 0 <= event <= 1
        or abs(candidate(0.60 * x + 0.20 * y + 0.20 * r) - q["joy"]) > 1e-10
    ):
        raise ValueError("invalid synergy or mismatch with JoyRM 14")
    return {
        "original": q["joy"],
        "event": candidate(event),
        "low": candidate(0),
        "high_bound": candidate(1),
    }


def audit(judge, game, counts):
    receipt = judge.evaluate(game)
    facts = []
    for b, f in zip(game["bosses"].values(), receipt["mechanisms"], strict=True):
        row, ratio = links(b, f)
        counts.update(row)
        facts.append(ratio)
    return scores(receipt["rule14"], mean(facts))


def bounds(rows):
    result = Counter(pairs=0, locked_correct=0, locked_wrong=0, can_change=0)
    for games in rows.values():
        if len(games) % 4:
            raise ValueError("partial menu")
        for offset in range(0, len(games), 4):
            wins = [g for g in games[offset : offset + 4] if g["win"]]
            for a, b in combinations(wins, 2):
                if a["high"] == b["high"]:
                    continue
                yes, no = (a, b) if a["high"] else (b, a)
                result["pairs"] += 1
                if yes["low"] > no["high_bound"]:
                    result["locked_correct"] += 1
                elif no["low"] > yes["high_bound"]:
                    result["locked_wrong"] += 1
                else:
                    result["can_change"] += 1
    return result


def continuation_review(judge):
    out = {}
    counts = {h: Counter() for h in ROLES}
    rows = {h: defaultdict(list) for h in ROLES}
    benchmark = {h: Pulse(h) for h in ROLES}
    reference = json.loads(Path("runs/joy14/held.json").read_text())["options"]
    records = ((k, g) for _, k, _, train, g in traces() if not train)
    for (key, old), (same, g) in zip(held(), records, strict=True):
        if key[0] != same or strip(g) != old:
            raise ValueError("continuation alignment")
        hero = same.split("-")[0]
        p = benchmark[hero]
        r = {
            "win": g["won"],
            "high": g["won"] and p.target(thin(old)) >= p.reference["cut"],
        }
        if r["win"]:
            r.update(audit(judge, g, counts[hero]))
        rows[hero][key].append(r)
    for hero in ROLES:
        comparison = describe(rows[hero], ("original", "event"), "event")
        ref = reference[hero]
        if (
            comparison["counts"] != ref["counts"]
            or comparison["agreement"]["original"] != ref["agreement"]["joy14"]
        ):
            raise ValueError("historical comparison changed")
        out[hero] = {
            "observed": counts[hero],
            "bounds": bounds(rows[hero]),
            "comparison": comparison,
        }
    return out


def policy_review(judge):
    out = {}
    for label in ("binary", "joy14"):
        dirs = [check(panel, label) for panel in ("dev", "fresh")]
        out[label] = {}
        for role in ROLES:
            counts = Counter()
            for panel, base in zip(("dev", "fresh"), dirs, strict=True):
                for s in PANELS[panel]:
                    (g,) = read(base / f"{role}-{s}.gz")
                    if g["won"]:
                        audit(judge, g, counts)
            out[label][role] = counts
            print(label, role, counts, flush=True)
    return out


def opportunities(judge):
    """Evaluation-only exposure to native discard payoffs. Never read in fitting."""
    from effect_rules import load_vocab

    tokens = load_vocab()
    modes = {
        effect: {
            k
            for k, levels in judge.catalog.items()
            if any({"on_discard", effect} <= set(tags) for tags in levels)
        }
        for effect in ("energy", "draw")
    }
    groups = {}

    def analyze(label, games):
        counts = Counter()
        examples = {tag: set() for tag in modes}
        for key, g in games:
            counts.update(starts=1, wins=g["won"])
            for _, _, opts, i, _ in g.get("picks", []):
                ids = [tokens[k][1] if t == 17 else None for t, k in opts]
                for tag, keys in modes.items():
                    counts[tag + "_offered"] += bool(set(ids) & keys)
                    counts[tag + "_picked"] += ids[i] in keys
            if not g["won"]:
                continue
            owned = {k for k, _ in g["deck"]}
            for tag, keys in modes.items():
                counts[tag + "_in_win"] += bool(keys & owned)
                if not keys & owned:
                    continue
                used = False
                for b in g["bosses"].values():
                    lo, n = b["original"]
                    _, plays = timeline(b)
                    for p in plays.values():
                        if (
                            p.uid in range(lo, lo + n)
                            and not p.generated
                            and p.key in keys
                            and p.auto
                            and p.source is not None
                            and (p.seen("gain") if tag == "energy" else p.drawn())
                        ):
                            used = True
                if used:
                    examples[tag].add(key)
                counts[tag + "_triggered_in_win"] += used
        for tag in modes:
            counts[tag + "_triggered_in_win"] += 0
            counts[tag + "_triggered_openings"] = len(examples[tag])
            if label == "historical":
                for suffix in ("_offered", "_picked"):
                    counts.pop(tag + suffix, None)
        groups[label] = counts

    def natural(label):
        for panel in ("dev", "fresh"):
            base = check(panel, label)
            for s in PANELS[panel]:
                key = f"Silent-{s}"
                (g,) = read(base / (key + ".gz"))
                yield key, g

    for label in ("binary", "joy14"):
        analyze(label, natural(label))
    analyze(
        "historical",
        ((k, g) for _, k, _, train, g in traces() if train and k.startswith("Silent-")),
    )
    if groups["historical"]["wins"] != 637:
        raise ValueError("training panel changed")
    return {"categories": {k: sorted(v) for k, v in modes.items()}, "Silent": groups}


def report():
    """Publish summary statistics only. Raw fights and intervention keys stay local."""
    from joy15_replay import summarize
    from joy15_swap import ARMS, PANEL

    def load(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    proof = summarize(load("null"))
    swap = load("swap")
    menus = load("menus")
    policies = load("policies")
    examples = load("coverage")
    for role in ROLES:
        replay = proof[role]
        if replay["games"] != 4 or replay["fights"] != 8:
            raise ValueError("incomplete replay pilot")
        if swap[role]["menus"] != len(PANEL) or "contrast_pp" not in swap[role]:
            raise ValueError("incomplete post-menu experiment")
        for arm in ARMS:
            for metric in ("win", "highlight"):
                row = swap[role][arm][metric]
                if (
                    row["total"]
                    != swap[role]["binary"][metric]["total"]
                    + row["gained"]
                    - row["lost"]
                ):
                    raise ValueError("unpaired change")
        counts = menus[role]["comparison"]["counts"]
        if (
            counts["discordant"] != menus[role]["bounds"]["pairs"]
            or counts["wins"] * 2 != menus[role]["observed"]["fights"]
        ):
            raise ValueError("different evaluation samples")
    for label in ("binary", "joy14"):
        if examples["Silent"][label]["wins"] * 2 != policies[label]["Silent"]["fights"]:
            raise ValueError("different winning subsets")
    return {
        "scope": "Review only. No effects disabled and no new training. Pulse is a rule proxy.",
        "paired_policy_runs": policies,
        "discard_exposure": examples,
        "observational_comparator": menus,
        "no_intervention_replay": proof,
        "post_pick_swap": swap,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["menus", "policies", "coverage", "report"])
    sample = ap.parse_args().sample
    ROOT.mkdir(exist_ok=True, parents=True)
    if sample == "report":
        out = Path("results/joy15-review.json")
        out.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
        print("verified", out)
        raise SystemExit
    fn = {
        "menus": continuation_review,
        "policies": policy_review,
        "coverage": opportunities,
    }[sample]
    result = fn(Joy14RewardModel())
    (ROOT / (sample + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
