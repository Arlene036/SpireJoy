"""Same PPO and paired menu objective. Hide victory from every learner-facing return in joy."""

from g73_policy import step as update
from g76_collect import collect as rollout


def collect(t):
    if t[6] != "finish":
        return rollout(t)
    m, rows = rollout((*t[:6], "late", *t[7:]))
    if t[5] and (
        m["fork_type"] != "combat"
        or rows[0]["index"] != len(t[4])
        or "branches" not in rows[0]
    ):
        raise ValueError("missing combat intervention")
    m["kind"] = "finish"
    return m, rows


def hide(x):
    out = dict(x, won=0)
    if "streams" in x:
        out["streams"] = [hide(v) for v in x["streams"]]
    return out


def without_win(data):
    return [
        (
            hide(m),
            [
                dict(r, branches=[hide(b) for b in r["branches"]])
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for m, rows in data
    ]


def step(net, opt, data, arm, anchor, name):
    opt_data = without_win(data) if name == "joy" else data
    stats = update(net, opt, opt_data, arm, "split", anchor, arm)
    if name == "joy":
        stats["reward"] = "J/2"
    return stats
