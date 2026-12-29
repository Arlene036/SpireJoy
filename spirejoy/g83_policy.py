"""Keep reward comparisons fixed while changing exploration and start states."""

from collections import Counter

from g73_policy import step
from g79_policy import FAMILY
from g83_collect import collect

DRAFT = {"draft", "early", "middle", "late"}
RESTORED = {"early", "middle", "late", "boss", "lead1", "lead2"}


def rollout(job):
    key = job[6]
    if (key in RESTORED) != bool(job[4]):
        raise ValueError("bad prefix")
    if key not in RESTORED:
        return collect(job)
    # 'late' in the reusable sampler pins the fork to the exact prefix end.
    meta, rows = collect((*job[:6], "late", *job[7:]))
    meta["kind"] = key
    if (
        not rows
        or rows[0]["index"] != len(job[4])
        or (job[5] and "branches" not in rows[0])
    ):
        raise ValueError("missing menu after restart")
    if key in DRAFT and "outcomes" in meta:
        y = meta["outcomes"]
        if y["act"] != {"early": 1, "middle": 2, "late": 3}[key]:
            raise ValueError("wrong draft stratum")
        y["phase"] = key
    return meta, rows


def audit(data):
    summary = {}
    for (a, items), (b, other) in zip(data[::2], data[1::2], strict=True):
        if any(a[k] != b[k] for k in ("hero", "opening", "kind", "restart")) or any(
            "branches" in r for r in other
        ):
            raise ValueError("bad pair")
        kind = a["kind"]
        restored = bool(a["restart"])
        if restored != (kind in RESTORED):
            raise ValueError("wrong group")
        c = summary.setdefault(a["hero"] + "/" + kind, Counter())
        c.update(
            pairs=1,
            menus=0,
            options=0,
            attempts=0,
            wins=a["won"] + b["won"],
            pass1=sum(x["acts"] >= 1 for x in (a, b)),
            pass2=sum(x["acts"] >= 2 for x in (a, b)),
            pair_act_diff=int(a["acts"] != b["acts"]),
            caps=a["cap"] + b["cap"] + a["branch_cap"],
        )
        roots = [r for r in items if "branches" in r]
        if not roots:
            if restored:
                raise ValueError("missing restored menu")
            continue
        (r,) = roots
        expected = (
            "draft"
            if kind in DRAFT
            else "combat"
            if kind in ("boss", "lead1", "lead2")
            else kind
        )
        branches = r["branches"]
        n = 4 if expected == "draft" else 1
        if (
            FAMILY[r["dtype"]] != expected
            or len(branches) != r["n_classes"]
            or any(len(t["streams"]) != n for t in branches)
        ):
            raise ValueError("incomplete menu")
        c.update(
            menus=1,
            options=len(branches),
            attempts=n * len(branches),
            win_diff=int(len({t["won"] for t in branches}) > 1),
            act_diff=int(len({t["acts"] for t in branches}) > 1),
            fork_wins=sum(v["won"] for t in branches for v in t["streams"]),
        )
    return summary


def half_means(branch, act, bonus):
    trials = branch["streams"]
    if len(trials) != 4 or act not in (1, 2, 3):
        raise ValueError("incomplete draft")

    def combine(pair):
        z = {
            k: sum(x[k] for x in pair) / 2
            for k in ("won", "joy", "cleared", "acts", "local")
        }
        if bonus and act < 3:
            z["joy"] += 0.10 * sum(x["acts"] >= act for x in pair) / 2
        return z

    halves = [combine(trials[:2]), combine(trials[2:])]
    return dict(branch, streams=halves, joy=sum(t["joy"] for t in halves) / 2)


def training_data(data, arm):
    if arm not in ("win", "strict", "full", "bare"):
        raise ValueError(arm)
    return [
        (
            meta,
            [
                dict(
                    row,
                    branches=[
                        half_means(x, meta["outcomes"]["act"], arm in ("full", "bare"))
                        for x in row["branches"]
                    ],
                )
                if row["dtype"] == 10 and "branches" in row
                else row
                for row in items
            ],
        )
        for meta, items in data
    ]


def update(net, opt, data, arm, anchor):
    counts = audit(data)
    phase = "win" if arm == "win" else "full"
    stats = step(net, opt, training_data(data, arm), phase, "split", anchor, phase)
    if arm in ("full", "bare"):
        stats["reward"] = "(J+W)/2 + .05 B on swept drafts"
    stats["forks"] = counts
    if (
        stats["sweeps"] != sum(c["menus"] for c in counts.values())
        or stats["options"] != sum(c["options"] for c in counts.values())
        or stats["used_drafts"]
        != sum(c["menus"] for k, c in counts.items() if k.split("/")[1] in DRAFT)
    ):
        raise ValueError("wrong coverage")
    return stats
