"""Audit granted block through one following turn. Never called during policy fitting."""

from collections import Counter

from joyrm.realized import timeline


def margin(events, index):
    """Holding later gains and blocked demands fixed, how much would be uncovered?

    Stop at the first unexplained balance change, including silent resets. This
    is an accounting sensitivity check. It does not simulate a changed policy.
    """
    start, _, balance, event = events[index][1]
    if index < 1 or event[0] != "block" or event[1] <= 0:
        raise ValueError("expected a block gain")
    value = event[1]
    demand = gap = 0
    stop = "window"
    when = None
    if balance - events[index - 1][1][2] != value:
        stop = "unknown at gain"
    else:
        for _, (turn, _, now, a) in events[index + 1 :]:
            if turn < start or turn > start + 1:
                break
            if a[0] == "incoming":
                if balance - a[1] != now:
                    stop = "unreconciled demand"
                    break
                demand += a[1]
                if value - now > gap:
                    gap = value - now
                    when = turn
            elif balance + (a[1] if a[0] == "block" else 0) != now:
                stop = "reset" if now == 0 else "unreconciled balance"
                break
            balance = now
    return {
        "event": index,
        "gain": value,
        "gap": gap,
        "when": when,
        "absorbed": demand,
        "stop": stop,
    }


def report(game, sheet):
    rows = []
    if not game["won"]:
        return rows
    for m in sheet["matches"]:
        if m["family"] != "granted_return":
            continue
        for j, (boss, claims) in enumerate(
            zip(game["bosses"].values(), m["proofs"], strict=True), 1
        ):
            if not claims:
                continue
            e, p = timeline(boss)
            for row in claims:
                if "block" not in row["results"]:
                    continue
                after = p[row["result_play"]]
                for i, _ in after.events["block"]:
                    t = row["turn"]
                    before_reset = []
                    for _, (turn, _, shield, a) in e[i + 1 :]:
                        if (
                            turn < t
                            or turn > t + 1
                            or (shield == 0 and a[0] != "incoming")
                        ):
                            break
                        if a[0] == "incoming":
                            before_reset.append(a[1])
                    rows.append(
                        {
                            **margin(e, i),
                            "played": after.key,
                            "via": row["partner"],
                            "first": row["initial_turn"],
                            "turn": t,
                            "fight": j,
                            "later_blocked_before_reset": sum(before_reset),
                        }
                    )
    return rows


def audit():
    from echo_rewards import ROOT, inputs
    from joyrm.echo import EchoRewardModel
    from junction_data import write
    from v9_collect import read

    judge = EchoRewardModel()

    def data():
        for _, key, i, _, g in inputs():
            yield "train", key, i, g
        for path in sorted((ROOT / "held").glob("*/*.gz")):
            for fork, g in read(path)[1:]:
                yield "held", path.stem, fork[2:], g

    count = Counter()
    cases = []
    for split, key, trial, g in data():
        count[split] += 1
        if not g["won"] or not any(
            u for b in g["bosses"].values() for _, u in b["observed"]
        ):
            continue
        receipt = judge.evaluate(g)
        for row in report(g, receipt):
            cases.append({"split": split, "key": key, "trial": trial, **row})
    if count != {"train": 2272, "held": 720}:
        raise ValueError("incomplete audit")
    write(ROOT / "spend.json", cases)
    print(len(cases), "granted block events", flush=True)


if __name__ == "__main__":
    audit()
