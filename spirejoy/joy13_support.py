"""Diagnostic only. Trace post-discard support and audit the max gate on training data."""

from collections import Counter
from math import sqrt

from joy13_rewards import ROOT, inputs
from joyrm.joy13 import Joy13RewardModel
from joyrm.realized import timeline
from junction_data import write
from v9_score import raw


def support(b, row, catalog):
    """Decompose automatic plays by the sinks they can reach within the same turn."""
    events, plays = timeline(b)
    links = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    origins = {}
    paths = {}
    for i, p in plays.items():
        if (
            p.auto
            and p.source is not None
            and (
                "on_discard" in catalog.get(p.key, [[]])[0]
                or p.uid in b["observed"][i][1]
            )
        ):
            origins[i] = set()
        paths[i] = {i} if i in origins else set()
        for q in links["parents"][i]:
            if q in paths and plays[q].turn == p.turn and plays[q].uid != p.uid:
                paths[i].update(paths[q])
    for j, i, _ in links["ledger"]:
        for q in paths.get(i, ()):
            tag = events[j][1][-1]
            if tag[0] == "incoming":
                origins[q].add("block")
            elif (
                tag[0] == "hit"
                and tag[5][0] == "self"
                and events[j][1][0] == plays[q].turn
            ):
                origins[q].add("own" if q == i else "via")
            else:
                origins[q].add("unknown")
    sly = row["sly"]
    if (
        len(origins) != sly["native"] + sly["acquired"]
        or sum(bool(v) for v in origins.values()) != sly["paid"]
    ):
        raise ValueError("automatic play evidence drift")
    tally = Counter()
    for i, sinks in origins.items():
        tally["auto"] += 1
        tally["reachable"] += int(bool(sinks))
        tally["direct"] += int("own" in sinks)
        tally["via_only"] += int("via" in sinks and "own" not in sinks)
        tally["block_only"] += int(sinks == {"block"})
        tally["unresolved"] += int("unknown" in sinks)
        tally["support_actions"] += int(plays[i].drawn() or plays[i].seen("gain"))
        tally["support_with_downstream_hit"] += int(
            ("via" in sinks) and (plays[i].drawn() or plays[i].seen("gain"))
        )
    tally.update(
        fights=1,
        discard=sly["discarded"],
        eligible=sly["eligible"],
        paid_no_link=int(sly["paid"] > 0 and sly["linked"] == 0),
        linked=int(sly["linked"] > 0),
        effective_shivs=int(row["tokens"][1] > 0),
        shiv_generated=row["tokens"][0],
        shiv_used=row["tokens"][1],
        shiv_damage=row["tokens"][2],
        damage=row["damage"],
    )
    return tally


def audit():
    judge = Joy13RewardModel()
    totals = Counter()
    for _, key, _, _, g in inputs():
        if not key.startswith("Silent-") or not g["won"]:
            continue
        r = judge.evaluate(g)
        fs = r["mechanisms"]
        for b, f in zip(g["bosses"].values(), fs, strict=True):
            totals.update(support(b, f, judge.catalog))
        styles = r["rule13"]["styles"]
        totals.update(wins=1)
        if styles["sly_cycle"] > 0:
            totals["positive"] += 1
            totals["beaten_by_shiv"] += int(styles["shiv"] > styles["sly_cycle"])
            totals["beaten_by_poison"] += int(styles["poison"] > styles["sly_cycle"])
            totals["beaten_by_burst"] += int(styles["burst"] > styles["sly_cycle"])
            totals["coincident_reuse"] += int(r["rule13"]["reuse"] > 0)
            totals["linked_fraction"] += (
                sum(f["sly"]["linked"] / f["damage"] for f in fs) / 2
            )
            totals["mean_sly"] += styles["sly_cycle"]
            totals["mean_best"] += max(styles.values())
            # Check that the generated blade measure has the expected units.
            if (
                abs(
                    styles["shiv"]
                    - sum(
                        sqrt(
                            f["tokens"][1]
                            / max(1, f["tokens"][0])
                            * f["tokens"][2]
                            / f["damage"]
                        )
                        for f in fs
                    )
                    / 2
                )
                > 1e-8
            ):
                raise ValueError("inconsistent generated token audit")
    write(ROOT / "support.json", totals)
    print(totals)


if __name__ == "__main__":
    audit()
