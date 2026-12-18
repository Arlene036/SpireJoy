"""Out-of-training checks on elapsed turns, receipts and sensitivity to presumed support."""

from collections import Counter, defaultdict
from statistics import mean

from ember_rewards import ROOT
from joyrm.ember import EmberRewardModel, components
from junction_data import write
from pulse_reward import Pulse
from tandem_alignment import describe, held
from v9_collect import ROLES


def stress():
    judge = EmberRewardModel()
    rows = defaultdict(list)
    q = {h: Pulse(h) for h in ROLES}
    counts = defaultdict(Counter)
    grouped = defaultdict(lambda: defaultdict(list))
    reasons = defaultdict(Counter)
    for k, g in held():
        h = k[0].split("-")[0]
        if not g["won"]:
            rows[k].append({"win": False})
            continue
        r = judge.evaluate(g)
        a = counts[h]
        a.update(wins=1, gaps=int(bool(r["gap_cost"])))
        if r["gap_cost"]:
            for item in r["audit"]:
                if item["decision"] == "unsupported":
                    reasons[h].update(
                        v for gaps in item["missing_roles"].values() for v in gaps
                    )
        turns = 0
        early = []
        extra = []
        strict = []
        for b, ev, f in zip(
            g["bosses"].values(), r["evidence"], r["fights"], strict=True
        ):
            events = b["events"]
            turns += max(t for _, (t, *_) in events)
            early_amount = extra_amount = strict_amount = 0
            for x in ev["returns"]:
                n = x["damage"]
                a.update(plays=1, damage=n)
                if x["turn"] <= 6:
                    early_amount += n
                else:
                    a.update(late_damage=n)
                if x["drawer"] is not None:
                    extra_amount += n
                    strict_amount += n
                    a.update(extra_damage=n)
                else:
                    delay = x["turn"] - events[x["burn"]][1][0]
                    a.update(natural_damage=n)
                    if delay > 1:
                        a.update(stale_damage=n)
                    else:
                        strict_amount += n
            for to, amt in [
                (early, early_amount),
                (extra, extra_amount),
                (strict, strict_amount),
            ]:
                to.append((amt / f["effective_damage"]) ** 0.5)
        grouped[h]["long" if turns > 16 else "short"].append(
            [turns, r["recurrence"], r["return_bonus"], r["scaling"], r["growth_bonus"]]
        )

        def variant(e, r=r):
            return components(
                r["realized"],
                r["combat"],
                r["conversion"],
                r["scaling"],
                e,
                r["off_axis"],
            )[0]

        rows[k].append(
            {
                "win": True,
                "high": q[h].target(g) >= q[h].reference["cut"],
                "ember": r["joy"],
                "early": variant(mean(early)),
                "extra_only": variant(mean(extra)),
                "recent": variant(mean(strict)),
            }
        )
    if sum(map(len, rows.values())) != 784:
        raise ValueError("incomplete stress panel")
    data = {}
    for h in ROLES:
        subset = {k: v for k, v in rows.items() if k[0].startswith(h + "-")}
        data[h] = {
            "counts": counts[h],
            "gap_roles": reasons[h],
            "duration": {
                t: {
                    "wins": len(v),
                    "mean": dict(
                        zip(
                            ("turns", "E", "return_bonus", "S", "growth_bonus"),
                            map(mean, zip(*v, strict=True)),
                            strict=True,
                        )
                    ),
                }
                for t, v in grouped[h].items()
            },
            "sensitivity": describe(
                subset, ("ember", "early", "extra_only", "recent"), "ember"
            ),
        }
    write(ROOT / "stress.json", data)
    print(data)


if __name__ == "__main__":
    stress()
