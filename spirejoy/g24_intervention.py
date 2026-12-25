"""Offline causal check on the two pre-existing Graph 23 held-out cases.

At most one legal action substituted per full replay. New labels are never
exported to training or the live assistant.
"""

from collections import Counter
from pathlib import Path

from g21_collect import write
from g23_run import ACTORS, FOLDER
from g24_opportunities import replay, windows
from joyrm.joy17 import Joy17RewardModel
from kg_report import Pulse, mesh_observe, strip, thin


def summary(g, f, cut):
    b = g["bosses"][str(f)]
    s = {"turns": b["turns"], "win": int(g["won"])}
    after = Counter()
    uids = set()
    for j, (_, (_, _, _, e)) in enumerate(b["events"]):
        if j < cut:
            continue
        uids.update(b["observed"][j][1])
        if e[0] == "discard":
            after["discard"] += 1
        if e[0] == "play":
            after["play"] += 1
            if e[3]:
                after["auto"] += 1
            if e[3] and e[1] in uids:
                after["flagged_auto"] += 1
    s["counts"] = after
    s["flagged"] = len(uids)
    if g["won"]:
        p = Pulse("Silent")
        clean = {k: v for k, v in g.items() if k != "kg"}
        s["joy"] = Joy17RewardModel().evaluate(clean)["joy"]
        s["pulse"] = p.target(thin(mesh_observe.strip(strip(clean))))
        s["high"] = int(s["pulse"] >= p.reference["cut"])
    return s


def review(s):
    def run(override=None):
        return replay(ACTORS["guide"], FOLDER / "guide", "Silent", s, override)

    g, trace = run()
    cases = []
    for f, b in g["bosses"].items():
        for start, end, t, uid in windows(b, "MASTER_PLANNER"):
            legal = [
                (j, c, i, v - z, index)
                for j, (battle, turn, i, _, actions, _, z, _, index) in enumerate(trace)
                if str(battle) == f and start < i <= end and turn == t
                for c, ids, v in actions
                if ids == [uid]
            ]
            if not legal:
                raise ValueError("no opportunity")
            j, cl, cut, d, index = legal[0]
            other, prefix = run((index, cl))
            ob = other["bosses"][f]
            if (
                prefix[: j + 1] != trace[: j + 1]
                or ob["events"][:cut] != b["events"][:cut]
                or "cap" in other
            ):
                raise ValueError("diverged before intervention")
            played = next(
                (e for _, (_, _, _, e) in ob["events"][cut:] if e[0] == "play"), None
            )
            if not played or played[1] != uid or played[3]:
                raise ValueError("wrong intervention")
            row = {
                "opening": s,
                "battle": int(f),
                "turn": t,
                "gap": d,
                "original": summary(g, f, cut),
                "single_change": summary(other, f, cut),
            }
            print(row, flush=True)
            cases.append(row)
    return cases


if __name__ == "__main__":
    records = review(113303196) + review(113303494)
    if len(records) != 8:
        raise ValueError("case drift")
    write(Path("results/graph24-plays23.json"), records)
