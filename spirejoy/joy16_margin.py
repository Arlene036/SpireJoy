"""Where does evidence get lost between menu outcomes and the deployed readout?"""

from collections import Counter, defaultdict

import numpy as np

import joy14_rewards
from chord_loss import GAIN, SMOOTH, preferences
from joy16_diagnose import policies
from joy16_rewards import ROOT, load
from junction_data import menu, write
from mesh_fit import comparisons

BOUND = GAIN * np.log((2 + SMOOTH) / SMOOTH)


def compare(initial, actual, old, new):
    """Report a change in pair target, not a bound on all network updates."""
    initial = np.asarray(initial)
    i, j = np.triu_indices(4, 1)
    gap = initial[i] - initial[j]
    diff = actual[i] - actual[j]

    def shift(x):
        y = preferences(x)[i, j]
        return GAIN * np.log(y / (1 - y))

    u, v = shift(old), shift(new)
    if abs(v).max() > BOUND + 1e-8:
        raise ValueError("invalid smoothed contrast")
    oppose = gap * v < 0
    cannot = oppose & (abs(gap) > BOUND)
    remains = oppose & ((gap + v) * gap > 0)
    raw_diff = abs(u - v)
    lead = int(initial.argmax())
    y = new.mean(0)
    c = Counter(
        menus=1,
        pairs=len(gap),
        opposed=int(oppose.sum()),
        beyond=int(cannot.sum()),
        target_still_parent=int(remains.sum()),
        stays=int((oppose & (gap * diff > 0)).sum()),
        total_target_change=float(raw_diff.sum()),
        preference_reversal=int((u * v < -1e-10).sum()),
        target_reversal=int(((gap + u) * (gap + v) < -1e-10).sum()),
    )
    if (y == y.max()).sum() == 1 and lead != int(y.argmax()):
        top = int(y.argmax())
        c.update(
            disagree=1,
            wider=int(initial[lead] - initial[top] > BOUND),
            against=int(actual[lead] > actual[top]),
            fixed=int(actual.argmax() == top),
        )
    return c


def main():
    rows = list(comparisons(load()))
    prev = list(comparisons(joy14_rewards.load()))
    scores, weights = policies([r for r, _, _ in rows])
    report = defaultdict(Counter)
    for i, ((r, x, _), (before, y, _)) in enumerate(zip(rows, prev, strict=True)):
        if r != before or not np.array_equal(x[:, :, 0], y[:, :, 0]):
            raise ValueError("different states or outcomes")
        temp = menu(r)["temp"]
        z = scores["parent"][i] / temp
        a = scores["joy16"][i] / temp
        c = compare(z, a, y[:, :, 1], x[:, :, 1])
        report[r["key"].split("-")[0]].update(c)
    if sum(c["pairs"] for c in report.values()) != 960:
        raise ValueError("missing menus")
    write(
        ROOT / "margins.json",
        {"max_target_shift": float(BOUND), "roles": report, "weights": weights},
    )
    print(report)


if __name__ == "__main__":
    main()
