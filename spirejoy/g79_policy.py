"""A matched test of terminal boss-act credit in a graph-guided actor."""

from collections import Counter

from g73_policy import step
from g76_collect import collect

FAMILY = {9: "map", 15: "rest", 10: "draft", 1: "combat", 2: "combat"}


def with_acts(x):
    # The existing packer evaluates (joy+won)/2. Leave the win field and
    # all original audit records intact, including the raw joy components.
    y = dict(x, joy=x["joy"] + x["acts"])
    if "streams" in x:
        y["streams"] = [with_acts(v) for v in x["streams"]]
    return y


def training_data(data, arm):
    if arm in ("win", "strict"):
        return data
    if arm not in ("bare", "full"):
        raise ValueError(arm)
    return [
        (
            with_acts(meta),
            [
                dict(row, branches=[with_acts(x) for x in row["branches"]])
                if "branches" in row
                else row
                for row in items
            ],
        )
        for meta, items in data
    ]


def update(net, opt, data, arm, anchor):
    phase = "win" if arm == "win" else "full"
    stats = step(net, opt, training_data(data, arm), phase, "split", anchor, phase)
    if arm in ("full", "bare"):
        stats["reward"] = "(J+W+A)/2"
    stats["forks"] = audit(data)
    cells = list(stats["forks"].values())
    if (
        stats["sweeps"] != sum(c["menus"] for c in cells)
        or stats["options"] != sum(c["options"] for c in cells)
        or stats["used_drafts"]
        != sum(c["menus"] for k, c in stats["forks"].items() if k.endswith("/draft"))
    ):
        raise ValueError("loss and log disagree")
    return stats


def audit(data):
    summary = {}
    for (a, items), (b, other) in zip(data[::2], data[1::2], strict=True):
        if (
            any(a[k] != b[k] for k in ("hero", "opening", "kind"))
            or a["restart"]
            or b["restart"]
            or any("branches" in x for x in other)
        ):
            raise ValueError("invalid pair")
        counts = summary.setdefault(a["hero"] + "/" + a["kind"], Counter())
        counts.update(
            pairs=1,
            menus=0,
            options=0,
            attempts=0,
            wins=a["won"] + b["won"],
            pass1=sum(v["acts"] >= 1 for v in (a, b)),
            pass2=sum(v["acts"] >= 2 for v in (a, b)),
            pair_act_diff=int(a["acts"] != b["acts"]),
            caps=a["cap"] + b["cap"] + a["branch_cap"],
        )
        roots = [x for x in items if "branches" in x]
        if not roots:
            continue
        (row,) = roots
        options = row["branches"]
        reps = 2 if a["kind"] == "draft" else 1
        if (
            FAMILY[row["dtype"]] != a["kind"]
            or len(options) != row["n_classes"]
            or any(len(x["streams"]) != reps for x in options)
        ):
            raise ValueError("incomplete legal menu")
        counts.update(
            menus=1,
            options=len(options),
            attempts=len(options) * reps,
            win_diff=int(len({x["won"] for x in options}) > 1),
            act_diff=int(len({x["acts"] for x in options}) > 1),
            fork_wins=sum(q["won"] for v in options for q in v["streams"]),
            fork_act1=sum(q["acts"] >= 1 for v in options for q in v["streams"]),
        )
    return summary


def rollout(job):
    result = collect(job)
    if result[0]["kind"] in ("map", "rest") and result[0]["fork_type"]:
        result[0]["fork_type"] = result[0]["kind"]
    return result
