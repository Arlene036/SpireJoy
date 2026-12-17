"""Post-fit response curve on historical forks. Never used for model selection."""

from collections import Counter

import numpy as np

from compass_probe import decompose, policies
from compass_trial import ROOT
from pulse_reward import Pulse
from replica_probe import BLOCKS, records
from v9_collect import ROLES


def curve(data):
    cuts = {k: Pulse(k).reference["cut"] for k in ROLES}
    output = {}
    for arm, full, weak in (
        ("win", "full_win", "binary"),
        ("rules", "full_rules", "rules"),
    ):
        series = output[arm] = {}
        for role, _, y, z in data:
            p, d = decompose(z[full], z[weak], 0.125)
            if y.shape != (4, len(p), 2):
                raise ValueError("expected four matched continuations")
            for k, beta in [
                ("prior", None),
                ("1", 1),
                ("1/2", 0.5),
                ("1/4", 0.25),
                ("1/8", 0.125),
                ("0", 0),
            ]:
                a = int(np.argmax(p if beta is None else beta * p + d))
                if k in ("1", "1/8") and a != np.argmax(z[full if k == "1" else weak]):
                    raise ValueError("rounding flipped an exported choice")
                w, s = y[:, a, :].T
                for g in (role, "pooled"):
                    c = series.setdefault(g, {}).setdefault(k, Counter())
                    c.update(
                        menus=1,
                        trials=len(w),
                        wins=int(w.sum()),
                        high=int((s >= cuts[role]).sum()),
                        changed=int(a != p.argmax()),
                        return_sum=float((0.2 * w + 0.8 * s).sum()),
                    )
    return output


def run():
    files = policies()
    return curve(
        [r for j in range(len(BLOCKS)) for r in records(j, files, answer_root=ROOT)]
    )


if __name__ == "__main__":
    import json

    result = run()
    print(json.dumps({k: v["pooled"] for k, v in result.items()}))
