"""Paired effects of combat interventions. No calls from actor or training."""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from joy15_evidence import links, scores
from joy15_panel import PANEL, ROOT, plan
from joy15_shadow import eligible, paid_path, resource_control, shadow
from joyrm.joy14 import Joy14RewardModel
from joyrm.realized import timeline
from v9_score import raw

# Each ledger hit counts once. Block is only evidence of conversion after it
# absorbs an incoming hit. A converted turn has at least one distinct supplier.
FIELDS = ("win", "d3", "d6", "total", "turns6", "turns")
MODES = ("blind", "avoid")


def measure(b, won):
    events, plays = timeline(b)
    if not events or events[0][1][3][0] != "begin" or type(won) is not bool:
        raise ValueError("missing combat evidence")
    graph = raw(b, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    damage = Counter()
    for _, (t, _, _, a) in events:
        if a[0] == "hit":
            damage[t] += max(0, a[2] - max(0, a[3]))
    valid = set()
    for j, i, amt in graph["ledger"]:
        t, _, _, a = events[j][1]
        if amt <= 0 or plays[i].turn != t:
            continue
        if (a[0] == "incoming" or a[0] == "hit" and a[5][0] == "self") and any(
            q in plays and plays[q].uid != plays[i].uid and plays[q].turn == t
            for q in graph["parents"][i]
        ):
            valid.add(t)
    return (
        int(won),
        sum(x for t, x in damage.items() if t <= 3),
        sum(x for t, x in damage.items() if t <= 6),
        sum(damage.values()),
        sum(t <= 6 for t in valid),
        len(valid),
    )


def select(arm, avoid):
    return arm | (8 if avoid and arm & 3 else 0)


def contrast(v, i, j=0, avoid=False):
    if i not in (1, 2, 4) or j not in (0, 1, 2, 4) or i == j:
        raise ValueError("bad mask")

    def diff(k):
        return [
            x - y
            for x, y in zip(v[select(k, avoid)], v[select(k | i, avoid)], strict=True)
        ]

    result = diff(0)
    if j:
        result = [x - y for x, y in zip(result, diff(j), strict=True)]
    return tuple(result)


def verify_prefix(full, disabled, ids):
    """A disabled dispatch may not change the trajectory before that play."""
    events = full["battle"]["events"]
    start = next(
        (i for i, (_, _, _, a) in events if a[0] == "play" and a[1] in ids), None
    )
    if start is None:
        if (
            disabled["blocked"]
            or full["battle"] != disabled["battle"]
            or full["won"] != disabled["won"]
        ):
            raise ValueError("unseen target changed outcome")
        return
    if (
        not disabled["blocked"]
        or disabled["blocked"][0] != events[start][1][3][1]
        or disabled["battle"]["events"][: start + 1] != events[: start + 1]
    ):
        raise ValueError("nonlocal effect before disabled play")


def validate(rows, original, ids, streams):
    by_stream = defaultdict(dict)
    constants = set()
    for r in rows:
        a = r["arm"]
        group = by_stream[r["stream"]]
        if a in group or r["u"] != ids:
            raise ValueError("duplicate or mismatched targets")
        constants.add((r["slot"], r["eligible"], r["slots"], r["name"], r["chained"]))
        expected = [
            uid
            for uid in r["attempted"]
            if any(uid == u and a & (1 << k) for k, u in enumerate(ids))
        ]
        if expected != r["blocked"]:
            raise ValueError("mismatched gate")
        if (
            r["stream"] == 0
            and a in (0, 16)
            and (
                original != r["battle"]
                or not r["won"]
                or not set(ids) <= set(r["attempted"])
            )
        ):
            raise ValueError("null replay drift")
        group[a] = r
    if (
        len(constants) != 1
        or len(set(streams)) != len(streams)
        or set(by_stream) != set(streams)
    ):
        raise ValueError("unpaired stream")
    slot, eligible, n, _, _ = constants.pop()
    if not 0 <= eligible <= n or (slot == 0) != (eligible == 0) or not 0 <= slot <= n:
        raise ValueError("unverified slot")
    required = {0, 1, 2, 3, 8, 9, 10, 11}
    if slot:
        required.update([4, 5, 6, 13, 14])
    for stream, group in by_stream.items():
        if set(group) != required | ({16} if stream == 0 else set()):
            raise ValueError("incomplete panel")
        if group[8]["denied"] or group[8]["won"] != group[0]["won"]:
            raise ValueError("unstable paired stream")
        for mask in (1, 2, 3, 5, 6):
            if mask in group:
                verify_prefix(
                    group[mask & 4],
                    group[mask],
                    {u for i, u in enumerate(ids) if mask & (1 << i)},
                )
        for mask in (0, 1, 2, 3, 5, 6):
            if (
                mask in group
                and not group[8 | mask]["denied"]
                and group[8 | mask]["battle"] != group[mask]["battle"]
            ):
                raise ValueError("unexplained branch drift")
    return {s: by_stream[s] for s in sorted(by_stream)}


def avg(vectors):
    return tuple(mean(axis) for axis in zip(*vectors, strict=True))


def summary(vectors):
    return {k: round(x, 4) for k, x in zip(FIELDS, avg(vectors), strict=True)}


def stable(differences, index):
    signs = {1 if d[index] > 0 else -1 if d[index] < 0 else 0 for d in differences}
    return (
        "positive"
        if signs == {1}
        else "negative"
        if signs == {-1}
        else "zero"
        if signs == {0}
        else "mixed"
    )


def analyze(rows, original, pair, streams):
    blocks = validate(rows, original, pair, streams)
    full = blocks[0][0]
    bits = [1, 2, 4] if full["slot"] else [1, 2]
    values = [
        {a: measure(r["battle"], r["won"]) for a, r in group.items() if a != 16}
        for group in blocks.values()
    ]
    _, p = timeline(original)
    labels = [next(t.key for t in p.values() if t.uid == u) for u in pair] + [
        full["name"]
    ]
    paid = paid_path(original, pair)
    # A positive interaction may simply reflect lost access to one component.
    # Check both directions in the original action set and keep access as its
    # own outcome. Do not throw those arms out of the intent-to-disable sample.
    seen6 = [
        {
            mask: {
                a[1]
                for _, (t, _, _, a) in g[mask]["battle"]["events"]
                if t <= 6 and a[0] == "play"
            }
            for mask in [0, *bits]
        }
        for g in blocks.values()
    ]
    local = []
    for i, j in [(i, 0) for i in bits] + list(combinations(bits, 2)):
        diffs = [[contrast(v, i, j, mode == "avoid") for v in values] for mode in MODES]
        # A zero from a never-executed gate isn't evidence for redundancy.
        # Record ecological intent-to-disable effects as well as exposure.
        exposure = sum(
            all(
                u in g[0]["attempted"] for k, u in enumerate(pair) if (i | j) & (1 << k)
            )
            for g in blocks.values()
        )
        local.append(
            {
                "i": i,
                "j": j,
                "labels": [labels[k] for k in range(3) if (i | j) & (1 << k)],
                "d": diffs,
                "direct": any(
                    x.uid == pair[i - 1] and x.seen("hit") for x in p.values()
                )
                if i <= 2 and not j
                else None,
                "exposure6": sum(
                    all(u in seen[0] for k, u in enumerate(pair) if (i | j) & (1 << k))
                    for seen in seen6
                ),
                "cross6": sum(
                    all(
                        u in seen[(i | j) ^ (1 << k)]
                        for k, u in enumerate(pair)
                        if (i | j) & (1 << k)
                    )
                    for seen in seen6
                )
                if j
                else None,
                "exposure": exposure,
                "mechanism": full["mechanism"],
                "path": full["path"],
                "n": len(values),
                "paid": paid and j == 2,
                "max_d6": max(x[2] for v in values for x in v.values()),
            }
        )
    return local


def stability(rows):
    counts = Counter(total=len(rows))
    for r in rows:
        blind, avoid = r["d"]
        b, a = avg(blind), avg(avoid)
        if r["j"]:
            counts["no_cross6"] += r["cross6"] == 0
            counts["positive_no_cross6"] += (
                r["cross6"] == 0 and stable(blind + avoid, 2) == "positive"
            )
        counts["all_exposed6"] += r["exposure6"] == r["n"]
        counts["all_exposed"] += r["exposure"] == r["n"]
        counts["d6_positive_blind"] += b[2] > 0
        counts["d6_positive_avoid"] += a[2] > 0
        counts["d6_positive_lost"] += b[2] > 0 >= a[2]
        counts["d6_reversed"] += a[2] * b[2] < 0
        counts["win_only_positive"] += b[0] > 0 and b[2] <= 0 and b[4] <= 0
        counts["d6_blind_" + stable(blind, 2)] += 1
        counts["d6_all_" + stable(blind + avoid, 2)] += 1
        counts["conversion_all_" + stable(blind + avoid, 4)] += 1
        counts["early_opposite"] += b[1] * b[2] < 0
        counts["direction_replicated"] += blind[0][2] * avg(blind[1:])[2] > 0
        counts["null_output_but_conversion"] += b[2] == 0 and b[4] != 0
        counts["changed_d6_same_win"] += b[2] != 0 and all(t[0] == 0 for t in blind)
        counts["d6_changed"] += a[2] != b[2]
        if len(blind) == 6:
            counts["initial_sign_flip"] += avg(blind[:3])[2] * avg(avoid[:3])[2] < 0
            initial = [*blind[:3], *avoid[:3]]
            repeat = [*blind[3:], *avoid[3:]]
            counts["positive_initial"] += stable(initial, 2) == "positive"
            counts["positive_repeat"] += stable(repeat, 2) == "positive"
            counts["positive_initial_reversed"] += (
                stable(initial, 2) == "positive" and min(v[2] for v in repeat) < 0
            )
            counts["positive_all_observed_links"] += (
                stable(initial + repeat, 2) == "positive"
                and r["paid"]
                and r["j"] == 2
                and r["exposure6"] == r["n"]
            )
            counts["initial_mean_positive_held_negative"] += (
                avg(initial)[2] > 0 and avg(repeat)[2] < 0
            )
    return dict(counts)


def report(windows):
    model = Joy14RewardModel()
    result = {"windows": windows}
    batch = []
    private = []
    for role, cases in PANEL.items():
        counts = Counter()
        costs = []
        all_rows = []
        score_rows = []
        for idx, focus in cases:
            _, game, targets = plan(role, idx, focus)
            items = []
            streams = []
            for one, last in windows:
                with gzip.open(ROOT / f"{role}-{idx}-{one}-{last}.gz", "rt") as f:
                    items.extend(json.load(f))
                streams.extend(range(one, last + 1))
            if {str(r["id"]) for r in items} != set(targets):
                raise ValueError("missing boss")
            receipt = model.evaluate(game)
            event = []
            synergies = []
            for (key, (pair, _, _)), f in zip(
                targets.items(), receipt["mechanisms"], strict=True
            ):
                original = game["bosses"][key]
                event.append(links(original, f)[1])
                group = [r for r in items if str(r["id"]) == key]
                local = analyze(group, original, pair, streams)
                all_rows.extend(local)
                candidate = next(r for r in local if r["j"] == 2)
                screened = eligible(candidate)
                counts["signed_screen"] += screened is not None
                synergies.append(screened if candidate["cross6"] else None)
                counts.update(
                    paid_path=candidate["paid"],
                    supported_synergy=synergies[-1] is not None,
                )
                if candidate["mechanism"] == "refund":
                    result["nested_energy"] = resource_control(
                        group, original, pair, model.catalog
                    )
                private.append(
                    {
                        "role": role,
                        "case": idx,
                        "fight": key,
                        "targets": pair,
                        "slot": group[0]["slot"],
                        "stats": local,
                        "shadow": synergies[-1],
                    }
                )
                counts.update(
                    fights=1,
                    slots=group[0]["slots"],
                    activated=group[0]["eligible"],
                    relic_fights=bool(group[0]["slot"]),
                    chained=group[0]["chained"],
                )
                for x in local:
                    a, b = x["d"]
                    print(
                        role,
                        idx,
                        key,
                        x["mechanism"],
                        x["path"],
                        x["labels"],
                        "blind",
                        tuple(round(v, 1) for v in avg(a)),
                        "avoid",
                        round(avg(b)[2], 1),
                        "sign",
                        stable(a + b, 2),
                        "exposed",
                        x["exposure"],
                        "direct",
                        x["direct"],
                    )
            batch.append((receipt["rule14"], mean(event), synergies))
            score_rows.append(scores(receipt["rule14"], mean(event)))
            for r in items:
                a = r["arm"]
                costs.append(r["ms"])
                counts.update(
                    replays=1,
                    steps=r["steps"],
                    sentinel=a == 16,
                    exact=a == 0 and r["stream"] == 0,
                    first_four=a < 4,
                    paired_null=a == 8,
                    avoid=bool(a & 8 and a & 3),
                    blind_card=bool(a & 3 and not a & 8),
                    blind_attempted=bool(a & 3 and not a & 8 and r["blocked"]),
                    denied=r["denied"],
                    forced=r["forced"],
                    suppressed=len(r["blocked"]),
                    untouched=bool(a & 3) and not r["blocked"],
                    manual_avoid_change=bool(r["denied"]),
                )
        singles = [r for r in all_rows if not r["j"]]
        pairs = [r for r in all_rows if r["j"]]
        result[role] = {
            "counts": counts,
            "ms_mean": round(mean(costs), 1),
            "ms_median": round(median(costs), 1),
            "j14": round(mean(q["original"] for q in score_rows), 5),
            "j_event": round(mean(q["event"] for q in score_rows), 5),
            "single": stability(singles),
            "interaction": stability(pairs),
            "cards": stability([r for r in pairs if r["j"] != 4]),
            "with_relic": stability([r for r in pairs if r["j"] == 4]),
            "zero_direct": stability(
                [r for r in singles if r["i"] == 1 and not r["direct"]]
            ),
            "mean_delta": {
                mode: summary([avg(r["d"][i]) for r in singles])
                for i, mode in enumerate(MODES)
            },
        }
    result["shadow"] = {
        "coverage": sum(s is not None for _, _, vals in batch for s in vals),
        "planned": 2 * len(batch),
        "full_mix_stress_test_c": shadow(batch, 1)[0]["c"],
        "training_c": 0,
    }
    (ROOT / "local-effects.json").write_text(json.dumps(private) + "\n")
    return result


def energy_check():
    _, game, targets = plan("Silent", 123, "refund", "binary")
    with gzip.open(ROOT / "binary-Silent-123-0-0.gz", "rt") as f:
        cases = json.load(f)
    out = {}
    for i, (pair, kind, _) in targets.items():
        rows = [r for r in cases if str(r["id"]) == i]
        original = game["bosses"][i]
        validate(rows, original, pair, [0])
        if kind == "refund":
            out = resource_control(rows, original, pair, Joy14RewardModel().catalog)
    if not out.get("native_energy"):
        raise ValueError("missing native control")
    return out


if __name__ == "__main__":
    info = report([(0, 2), (3, 5)])
    info["native_control"] = energy_check()
    Path("results/joy15-probe.json").write_text(json.dumps(info, indent=2) + "\n")
