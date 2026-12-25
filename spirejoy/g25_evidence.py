"""Held-out functional checks. No graph membership or card list in the detector."""

import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from g21_collect import read, write
from g22_signal import cluster
from g25_run import FOLDER, MAIN, ROLES, TEST, prepare
from joyrm.lineage import transfers
from v9_score import raw

METRICS = (
    "same_pair",
    "same_relic_pair",
    "same_play_pair",
    "same_chain",
    "same_relic",
    "same_function",
    "both_bosses",
    "effective_three",
    "either_relic",
    "either_play",
)


def evidence(up, events, plays, ledger, original):
    """Resource providers to effective original plays. Group once per outcome class.

    Compare (provider type and key, beneficiary name, result) across bosses.
    A two-edge chain requires two distinct providers preceding the beneficiary.
    """
    start, n = original
    perm = range(start, start + n)
    direct = set()
    functions = set()
    depth = set()
    for pos, i, amt in ledger:
        if i not in plays or amt <= 0:
            continue
        benef = plays[i]
        if benef.uid not in perm or benef.generated:
            continue
        event = events[pos][1]
        effect = event[-1]
        if effect[0] == "incoming":
            outcome = "absorbed"
        elif effect[0] == "hit" and effect[5][0] == "self" and event[0] == benef.turn:
            outcome = "damage"
        else:
            continue
        for typ, src in up[i]:
            if typ == "relic" and src is not None:
                provider = src
            elif typ == "play" and src is not None and src < i:
                source = plays[src]
                if (
                    source.generated
                    or source.uid not in perm
                    or source.uid == benef.uid
                ):
                    continue
                provider = source.key
                for category, previous in up[src]:
                    if category == "play" and previous is not None and previous < src:
                        p = plays[previous]
                        if (
                            p.uid in perm
                            and not p.generated
                            and len({p.uid, source.uid, benef.uid}) == 3
                        ):
                            depth.add((p.key, source.key, benef.key, outcome))
            else:
                continue
            direct.add((typ, provider, benef.key, outcome))
            functions.add((typ, outcome))
    return direct, functions, depth


class Record(NamedTuple):
    turn: int
    uid: int
    key: str
    generated: bool


def play_index(events):
    # transfers() sees off-turn effects too. Use the same event scope rather
    # than the player-turn-only timeline, so automatic providers can be joined.
    made = set()
    plays = {}
    for i, (turn, _, _, event) in events:
        if event[0] == "gen":
            made.add(event[1])
        elif event[0] == "play":
            plays[i] = Record(turn, event[1], event[2], event[1] in made)
    return plays


def fight(b):
    events = b["events"]
    plays = play_index(events)
    graph = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    up, _, _ = transfers(b, graph)
    if plays.keys() != up.keys():
        raise ValueError("different play scopes")
    return evidence(up, events, plays, graph["ledger"], b["original"])


def indicators(x, y):
    a, f, t = x
    b, g, u = y
    same = a & b

    def contributors(v, who):
        return {r[1] for r in v if r[0] == who}

    vals = [
        same,
        contributors(same, "relic"),
        contributors(same, "play"),
        t & u,
        contributors(a, "relic") & contributors(b, "relic"),
        f & g,
        a and b,
        t | u,
        contributors(a | b, "relic"),
        contributors(a | b, "play"),
    ]
    return {k: int(bool(v)) for k, v in zip(METRICS, vals, strict=True)}


def main():
    report = json.loads(Path("results/graph25.json").read_text())
    groups = {}
    for h in ROLES:
        arms = {}
        for key in MAIN:
            if report["locks"][key] != prepare(key):
                raise ValueError("different actor")
            counts = Counter()
            values = []
            for s in TEST:
                (g,) = read(FOLDER / key / f"{h}-{s}.gz")
                x = Counter(starts=1, wins=int(g["won"]))
                if g["won"]:
                    first, second = [fight(b) for b in g["bosses"].values()]
                    x.update(indicators(first, second))
                counts.update(x)
                values.append([x[m] for m in METRICS])
            if counts["wins"] != report["cells"][key][h]["wins"]:
                raise ValueError("different total")
            arms[key] = values
            groups.setdefault(h, {})[key] = counts
        for k in ("guide", "win"):
            groups[h]["credit-" + k] = cluster(
                [
                    [a - b for a, b in zip(u, v, strict=True)]
                    for u, v in zip(arms["credit"], arms[k], strict=True)
                ]
            )
    write(
        Path("results/graph25-evidence.json"),
        {"fields": list(METRICS), "heroes": groups},
    )


if __name__ == "__main__":
    main()
