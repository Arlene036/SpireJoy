"""Post-hoc examples of two observed events. Never imported by training."""

from collections import defaultdict

from g14_cycle import cycle
from g21_collect import read, write
from g21_observe import turns
from g22_run import FOLDER, MAIN, OUT, TEST, prepare
from joyrm.joy17 import Joy17RewardModel
from joyrm.realized import timeline
from kg_report import Pulse, mesh_observe, strip, thin
from v2_blind import deck
from v9_score import raw

# Selected from the completed graph-on evaluation. No training menu IDs.
EXAMPLES = {"Ironclad": 112901008, "Silent": 112303337}


def inspect(b):
    events, plays = timeline(b)
    ledger = raw(b, k=max(t for _, (t, *_) in events), detail=True)["ledger"]
    chain = turns(events, plays, ledger, b["original"])
    stamps = defaultdict(list)
    for j, i, amount in ledger:
        if i in plays and amount > 0:
            stamps[i].append([j, events[j][1][3][0], amount])

    def info(i):
        p = plays[i]
        return {
            "index": i,
            "instance": p.uid,
            "turn": p.turn,
            "key": p.key,
            "auto": p.auto,
            "gain": p.seen("gain"),
            "funds": sorted(p.funds),
            "source": p.source,
            "ledger": stamps[i],
        }

    funded = []
    hits = []
    lo, n = b["original"]
    seen = {}
    for i, p in plays.items():
        for j in sorted(p.funds):
            src = plays[j]
            if (
                src.auto
                and src.source in plays
                and src.turn == p.turn
                and src.seen("gain")
                and 0 <= src.end < i
                and stamps[i]
            ):
                funded.append([info(src.source), info(j), info(i)])
        if p.auto or p.generated or p.uid not in range(lo, lo + n) or p.end <= i:
            continue
        if not any(
            e[1] == "hit" and events[e[0]][1][3][5][0] == "self" for e in stamps[i]
        ):
            continue
        key = (p.turn, p.uid, p.key)
        if key in seen:
            prior = plays[seen[key]]
            draws = [
                j
                for j, (_, (_, _, _, e)) in enumerate(events)
                if prior.end < j < i and e[0] == "draw" and e[1] == p.uid
            ]
            hits.append({"plays": [info(prior.i), info(i)], "draws_between": draws})
        seen[key] = i
    pools = [[j, t, sum(map(len, z[:3]))] for j, t, z in b["zones"] if t and not z[3]]
    return {
        "boss": b["boss"],
        "cycle": cycle(b),
        "small_pool_observations": [x for x in pools if 0 < x[2] <= 8],
        "turn_counts": chain,
        "funded": funded,
        "repeated_hits": hits,
    }


def main():
    result = {"locks": {k: prepare(k) for k in MAIN}}
    judge = Joy17RewardModel()
    for h, s in EXAMPLES.items():
        pulse = Pulse(h)
        if s not in TEST:
            raise ValueError("not in evaluation")
        x = result[h] = {"opening": s, "cut": pulse.reference["cut"]}
        for k in MAIN:
            g = read(FOLDER / k / f"{h}-{s}.gz")[0]
            g.pop("kg")
            z = x[k] = {
                "wins": int(g["won"]),
                "final_cards": len(g["deck"]),
                "deck": deck(g["deck"]),
            }
            if g["won"]:
                value = pulse.target(thin(mesh_observe.strip(strip(g))))
                z.update(
                    J=judge.evaluate(g)["joy"],
                    Pulse=value,
                    high=int(value >= x["cut"]),
                    fights={i: inspect(b) for i, b in g["bosses"].items()},
                )
        print(
            h,
            s,
            [(k, x[k]["wins"], x[k].get("high"), x[k]["final_cards"]) for k in MAIN],
        )
    a = result["Ironclad"]["guide"]["fights"]["20"]
    b = result["Silent"]["guide"]["fights"]
    if (
        not a["cycle"]["replay_after_compression"]
        or not any(r["draws_between"] for r in a["repeated_hits"])
        or not all(v["funded"] for v in b.values())
    ):
        raise ValueError("missing example")
    write(OUT / "examples.json", result)


if __name__ == "__main__":
    main()
