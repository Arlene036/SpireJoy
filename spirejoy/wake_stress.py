"""Held siblings only. Rotate hit amounts within fights as a chance-match diagnostic."""

from collections import Counter, defaultdict
from statistics import mean

from joyrm.wake import WakeRewardModel, match, packets
from junction_data import write
from wake_rewards import ROOT, held


def stress():
    counts = defaultdict(Counter)
    kinds = defaultdict(Counter)
    judge = WakeRewardModel()
    for (key, _), g in held():
        if not g["won"]:
            continue
        role = key.split("-")[0]
        r = judge.evaluate(g)
        deck = {k for k, _ in g["deck"]}
        c = counts[role]
        c.update(
            wins=1,
            paid=int(any(f["linked"] for f in r["delayed"])),
            bigger=r["reward"] > r["ember_reward"],
            smaller=r["reward"] < r["ember_reward"],
        )
        for b, d, v in zip(
            g["bosses"].values(), r["delayed"], r["evidence"], strict=True
        ):
            samples = packets(b, deck)
            c.update(
                eligible=d["eligible"],
                matched=d["matched"],
                linked=d["linked"],
                credited_repeat=v["repeated_damage"],
                dropped_repeat=sum(z["damage"] for z in v["excluded"]),
            )
            for x in d["packets"]:
                if len(x["sources"]) >= 2:
                    kinds[role][x["kind"]] += x["supported"]
            if len(samples) < 2:
                continue
            rotated = [match(samples, k) for k in range(1, len(samples))]
            c.update(
                testable=1,
                rotated_match=mean(sum(z["damage"] for z in rows) for rows in rotated),
                rotated_link=mean(
                    sum(z["supported"] for z in rows if len(z["sources"]) >= 2)
                    for rows in rotated
                ),
            )
    out = {"counts": counts, "linked_by_status": kinds}
    write(ROOT / "stress.json", out)
    print(out)


if __name__ == "__main__":
    stress()
