"""Separate unfinished fights from deaths and verify the whole observed trajectory."""

from g26_eval import STREAM
from g30_rollout import collect
from g38_design import ARMS
from g38_eval import POLICIES, read
from g38_report import save
from joyrm.realized import timeline
from joyrm.settled30 import credit, scalar, window


def examine(key, h, row):
    _, g = collect(POLICIES[key], h, row["opening"], STREAM)
    if g["cap"][0] != "turns" or g["picks"] != row["picks"] or row["won"]:
        raise ValueError("different interruption")
    b = max(g["bosses"].items(), key=lambda kv: int(kv[0]))[1]
    _, plays = timeline(b)
    last = max((p.turn for p in plays.values() if p.seen("hit")), default=0)
    limit = window(b, True)
    if b["cleared"] or limit < 100:
        raise ValueError("wrong encounter")
    count = sum(1 for p in plays.values() if 81 <= p.turn <= 100)
    return {
        "floor": g["floor"],
        "room": b["room"],
        "encounter": b["boss"],
        "last_hit": last,
        "plays_81_100": count,
        "window": limit,
        "early": scalar(credit(b)[0]),
        "last_hit_score": scalar(credit(b, limit=max(last, 1))[0]),
        "score_at_80": scalar(credit(b, limit=80)[0]),
        "late_hit_events": sum(
            1 for _, (t, _, _, event) in b["events"] if t > last and event[0] == "hit"
        ),
        "last_hit_axes": credit(b, limit=max(last, 1))[0],
        "full_axes": credit(b, limit=limit)[0],
        "full": scalar(credit(b, limit=limit)[0]),
        "run_score": row["complete_j"],
    }


def main():
    report = {}
    for name, confirm in (("primary", False), ("replication", True)):
        report[name] = {}
        for k in ARMS:
            for h, rs in read(k, confirm).items():
                if any(r["cap"] for r in rs):
                    report[name][k + "-" + h] = [
                        examine(k, h, r) for r in rs if r["cap"]
                    ]
    save("-timeouts", report)


if __name__ == "__main__":
    main()
