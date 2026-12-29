"""Change only the value of interventions. Keep all unswept advantages and diagnostics."""

from g73_policy import step
from g81_policy import DRAFT, audit
from g81_policy import rollout as parent
from joyrm.continuation82 import augmented, consecutive


def rollout(job):
    key = job[6]
    if key not in ("lead1", "lead2"):
        return parent(job)
    meta, rows = parent((*job[:6], "boss", *job[7:]))
    meta["lead"] = key
    return meta, rows


def training_data(data, arm):
    if arm in ("win", "strict"):
        return data
    if arm not in ("full", "bare"):
        raise ValueError(arm)
    return [
        (
            meta,
            [
                dict(r, branches=[augmented(z) for z in r["branches"]])
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for meta, rows in data
    ]


def update(net, opt, data, arm, anchor):
    counts = audit(data)
    phase = "win" if arm == "win" else "full"
    stats = step(net, opt, training_data(data, arm), phase, "split", anchor, phase)
    if arm in ("full", "bare"):
        stats["reward"] = "(J+W)/2 + C/2 on forks"
    stats["forks"] = counts
    signals = {}
    for meta, items in data:
        for r in items:
            if "branches" not in r:
                continue
            name = meta["hero"] + "/" + meta.get("lead", meta["kind"])
            acc = signals.setdefault(name, [0, 0, 0, 0, 0, 0])
            choices = r["branches"]
            c = [
                [consecutive(v["local"], v["won"]) for v in b["streams"]]
                for b in choices
            ]
            z = [v for trials in c for v in trials]
            values = [
                1,
                len(z),
                sum(v > 0 for v in z),
                sum(v == 1 for v in z),
                int(len({sum(t) for t in c}) > 1),
                int(len({b["won"] for b in choices}) > 1),
            ]
            signals[name] = [a + b for a, b in zip(acc, values, strict=True)]
    stats["consecutive"] = signals
    if (
        stats["sweeps"] != sum(c["menus"] for c in counts.values())
        or stats["options"] != sum(c["options"] for c in counts.values())
        or stats["used_drafts"]
        != sum(c["menus"] for k, c in counts.items() if k.split("/")[1] in DRAFT)
        or sum(v[1] for v in signals.values())
        != sum(c["attempts"] for c in counts.values())
    ):
        raise ValueError("incomplete menus")
    return stats
