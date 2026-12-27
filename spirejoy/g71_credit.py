"""Fork-only engine credit and a separate stage-progress control.

Leave JoyRM, terminal victories and every evaluation record unchanged.
"""

from statistics import fmean

from joyrm.settled30 import credit, window

AXES = ("chain", "flow", "reuse")


def engine(g, first):
    logs = g["bosses"]
    if set(logs) != {str(i) for i in range(len(logs))} or not 0 <= first <= len(logs):
        raise ValueError("missing combat history")
    fights = [logs[str(i)] for i in range(first, min(first + 3, len(logs)))]
    terms = [credit(b, limit=window(b, True))[0] for b in fights]
    if not all(0 <= t[k] <= 1 for k in AXES for t in terms):
        raise ValueError("invalid evidence")
    return {
        "engine": sum(fmean(t[k] for k in AXES) for t in terms) / 3,
        "observed": len(terms),
    }


def value(row, name, draft):
    if name == "win":
        return float(row["won"])
    if name not in ("full", "bare", "terminal", "bridge"):
        raise ValueError(name)
    j = row["joy"]
    if name != "terminal" and draft:
        j = 0.5 * (j + row["engine"])
    w = row["won"]
    if name == "bridge":
        w = 0.5 * w + 0.25 * row["acts"]
    return 0.5 * (j + w)


def learner_view(data, name):
    # The existing packer computes (won + joy)/2 for joint training.
    # Supply its residual on a temporary copy. Preserve true W for counters.
    def adapt(x, draft=False):
        if name == "win":
            return x
        return {**x, "joy": 2 * value(x, name, draft) - x["won"]}

    return [
        (
            adapt(m),
            [
                {**r, "branches": [adapt(x, r["dtype"] == 10) for x in r["branches"]]}
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for m, rows in data
    ]


def evidence(data):
    return [m["outcomes"] for m, _ in data if "outcomes" in m]
