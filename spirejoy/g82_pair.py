"""Development replay of two consecutive late boss fights, with no retries."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g81_handoff import paths
from g81_play import settings, stamp
from g81_reach import OUT, read
from v8_collect import digest

ROOT = Path("runs/g82")
PLANS = {
    "default": (1.0, 130),
    "cold": (0.3, 130),
    "save": (0.3, 260),
    "spend": (0.3, 60),
}
TRIALS = 16


def sources():
    bank = []
    for x in read():
        r = x["best"]
        if any(act == 3 and room == "boss" for _, act, _, _, room in r["gates"]):
            bank.append(("development", x["hero"], x["opening"], r))
    for h, x in paths().items():
        bank.append(("historical", h, x["opening"], x))
    return bank


def summarize(g):
    encounters = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    fights = [q for q in encounters if q["room"] == "boss" and q["act"] == 3]
    if len(fights) not in (1, 2) or g["won"] and len(fights) != 2:
        raise ValueError("wrong pair")
    stats = Counter(
        trials=1, won=int(g["won"]), cap=int("cap" in g), second=int(len(fights) == 2)
    )
    for key, r in zip(("first", "last"), fights, strict=False):
        events = Counter(a[3][0] for _, a in r["events"])
        stats[key + "_potions"] += events["potion"]
        stats[key + "_with_potion"] += int(events["potion"] > 0)
        stats[key + "_turns"] += r["turns"]
        stats[key + "_clears"] += int(r["cleared"])
        stats[key + "_cards"] += events["play"]
    if stats["first_clears"] != stats["second"]:
        raise ValueError("unexpected exit")
    return stats


def one(job):
    key, label, h, s, r, u = job
    i = next(j for j, act, _, _, room in r["gates"] if act == 3 and room == "boss")
    cut = r["actions"][:i]
    cmd, e = settings("strict", h, s, False)
    t, p = PLANS[key]
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
        SPIRE_STREAM=str(85000000 + u),
        SPIRE_FAMILIES60=f"{t},1,1",
        SPIRE_BLIND51=f"3,4,30,110,{p},150,33,4",
    )
    g = json.loads(execute(cmd, e).stdout)
    if (
        g["restart62"] != i
        or g["trace54"][:i] != cut
        or g["practice"]
        or g["retry"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("replay drift")
    return label, h, s, summarize(g)


def main(n):
    bank = sources()
    result = {
        "actor": stamp("strict"),
        "data": digest(OUT),
        "code": digest(Path(__file__)),
        "plans": PLANS,
        "reps": TRIALS,
        "report": {},
    }
    with ThreadPoolExecutor(n) as pool:
        for k in PLANS:
            group = result["report"][k] = {}
            trials = list(
                pool.map(one, [(k, *t, u) for t in bank for u in range(TRIALS)])
            )
            for key in ("development", "historical"):
                for h in HEROES:
                    label = f"{key}/{h}"
                    z = group[label] = Counter()
                    starts = set()
                    wins = set()
                    for b, hero, s, c in trials:
                        if b == key and h == hero:
                            z.update(c)
                            starts.add(s)
                            if c["won"]:
                                wins.add(s)
                    z.update(openings=len(starts), winning_starts=len(wins))
                    print(
                        k,
                        label,
                        *[
                            z[t]
                            for t in (
                                "trials",
                                "second",
                                "won",
                                "winning_starts",
                                "first_potions",
                                "last_potions",
                            )
                        ],
                        flush=True,
                    )
    Path("results/graph82-pair.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
