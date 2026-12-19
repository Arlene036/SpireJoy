"""Re-score each selected play and the unchanged run, retaining component attribution."""

import json

from g18_playtest import OUT, replay, write
from joyrm.joy17 import Joy17RewardModel
from v2_blind import name


def receipt(g):
    core = {k: v for k, v in g.items() if k != "kg"}
    return (
        Joy17RewardModel().evaluate(core)["rule17"] if core["won"] else {"reward": 0.0}
    )


def main():
    cases = json.loads((OUT / "cases.json").read_text())
    tests = json.loads((OUT / "playtest.json").read_text())
    rows = []
    for x in tests:
        (case,) = [v for v in cases if v["card"] == x["card"]]
        h, s = case["hero"], case["seed"]
        g, log = replay(h, s)
        b = g["bosses"][x["boss"]]
        start, n = b["original"]
        ids = {
            e[1]
            for _, (_, _, _, e) in b["events"]
            if e[0] == "draw" and name(e[2]) == x["card"] and start <= e[1] < start + n
        }
        lead = next(
            r
            for r in log
            if str(r[0]) == x["boss"] and any(uid in ids for uid, _ in r[3])
        )
        (reference,) = [a for a in x["arms"] if a["baseline"]]
        before = receipt(g)
        if lead[1] != x["turn"] or before["reward"] != reference["reward"]:
            raise ValueError("wrong reference")
        for a in x["arms"]:
            if not a["target"]:
                continue
            after = receipt(replay(h, s, lead[-1], a["index"])[0])
            if after["reward"] != a["reward"]:
                raise ValueError("wrong branch")
            row = {
                "card": x["card"],
                "boss": x["boss"],
                "index": a["index"],
                "before": before,
                "after": after,
            }
            rows.append(row)
            print(row["card"], row["boss"], after, flush=True)
    write(OUT / "components.json", rows)


if __name__ == "__main__":
    main()
