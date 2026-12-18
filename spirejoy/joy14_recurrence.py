"""Post-hoc check for missed repeated single-step generated hits. Scores only C."""

import json
from collections import Counter, defaultdict
from math import sqrt

from joy14_rewards import ROOT
from joyrm.joy13 import combine
from joyrm.joy14 import Joy14RewardModel
from joyrm.realized import timeline
from joyrm.wake import thin
from junction_data import write
from mesh_observe import strip
from mesh_replay import traces
from pulse_reward import Pulse
from tandem_alignment import describe
from v9_score import raw
from wake_rewards import held


def missed(b, catalog):
    """Restrict to graph depth one. Exclude passive sources even if stacks overlap."""
    from joyrm.echo import source_index

    events, plays = timeline(b)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    status = source_index(plays, catalog)
    prior = False
    eligible = set()
    for j, (t, _, _, a) in events:
        if a[0] == "gen":
            if not prior and a[2] == "SHIV" and a[4]:
                eligible.add(a[1])
            continue
        prior = (
            a[0] == "flash"
            and a[2] == "self"
            and b["observed"][j][0] == "self"
            and a[1] in status
        )
    depth = {}
    for i, p in plays.items():
        depth[i] = max(
            (
                1 + depth[q]
                for q in graph["parents"][i]
                if q in depth and plays[q].turn == p.turn and plays[q].uid != p.uid
            ),
            default=0,
        )
    lost = Counter()
    for j, i, amt in graph["ledger"]:
        t, _, _, a = events[j][1]
        if (
            a[0] == "hit"
            and a[5][0] == "self"
            and i in plays
            and plays[i].turn == t
            and plays[i].uid in eligible
            and depth[i] == 1
        ):
            lost[t] += amt
    return lost


def restore(f, lost, turns):
    w = f["flow"]
    extra = sum(lost.values()) if len(lost) >= turns else 0
    if w["impact"] + extra > w["budget"] + 1e-6 or w["peak"] < 0:
        raise ValueError("duplicate contribution")
    return dict(f, conversion=sqrt((w["impact"] + extra) / w["budget"]))


def main():
    judge = Joy14RewardModel()
    pulse = Pulse("Silent")
    rows = defaultdict(list)
    c = Counter()
    gs = ((k, g) for _, k, _, train, g in traces() if not train)
    for (k, old), (key, g) in zip(held(), gs, strict=True):
        if key != k[0] or strip(g) != old:
            raise ValueError("different holdout")
        if not key.startswith("Silent-"):
            continue
        v = {
            "win": g["won"],
            "high": g["won"] and pulse.target(thin(old)) >= pulse.reference["cut"],
        }
        if g["won"]:
            r = judge.evaluate(g)
            v["current"] = r["reward"]
            lost = [missed(b, judge.catalog) for b in g["bosses"].values()]
            c.update(
                wins=1, affected=any(lost), recurrent=any(len(x) >= 2 for x in lost)
            )
            for label, n in [("all", 1), ("two_turns", 2)]:
                fs = [
                    restore(f, x, n) for f, x in zip(r["mechanisms"], lost, strict=True)
                ]
                v[label] = combine(fs)["reward"]
        rows[k].append(v)
    result = describe(rows, ("current", "all", "two_turns"), "current")
    ref = json.loads((ROOT / "held.json").read_text())["options"]["Silent"]
    if (
        result["counts"] != ref["counts"]
        or result["agreement"]["current"] != ref["agreement"]["joy14"]
    ):
        raise ValueError("different comparison")
    print(c, result["agreement"])
    write(ROOT / "recurrence.json", {"wins": c, "pairs": result})


if __name__ == "__main__":
    main()
