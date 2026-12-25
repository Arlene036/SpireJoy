"""Freeze the two contenders before fitting. Compare branch evidence and score movement.

All data come from existing matched menus. No actor, optimizer or reward imports.
"""

from collections import Counter

import numpy as np


def compare(scores, panels, values, columns, *, atol=1e-6):
    """Contrast the initial graph and base actions within each changed menu.

    Each values[i] has one row per legal action and one column per outcome.
    Off scores isolate movement without online graph support. Margin changes
    include all training gradients and do not identify the effect of one loss.
    """
    n = len(panels)
    if n != len(values) or any(len(v) != n for v in scores.values()):
        raise ValueError("incomplete menus")
    counts = Counter(menus=n)
    differences = []
    for i in range(n):
        graph = int(np.argmax(scores["parent"][i]))
        base = int(np.argmax(scores["parentOff"][i]))
        obs = values[i]
        if obs.shape != (len(scores["parent"][i]), len(columns)):
            raise ValueError("different action space")
        if graph == base:
            continue

        def gap(k, i=i, graph=graph, base=base):
            row = scores[k][i]
            return float(row[graph]) - float(row[base])

        row = dict(zip(columns, obs[graph] - obs[base], strict=True))
        row["base_gap"] = gap("parentOff")
        row["graph_gap"] = gap("parent")
        for k in ("win", "guide", "credit"):
            row[k + "_update"] = gap(k + "Off") - gap("parentOff")
            counts[k + "_kept_off"] += int(np.argmax(scores[k + "Off"][i]) == graph)
            counts[k + "_kept_on"] += int(np.argmax(scores[k][i]) == graph)
        row["vs_guide"] = gap("creditOff") - gap("guideOff")
        row["vs_win"] = gap("creditOff") - gap("winOff")
        counts["switches"] += 1
        counts["with_partner"] += int(graph in panels[i])
        counts["lost_partner"] += int(base in panels[i])
        differences.append(row)
    result = {"counts": counts}
    if not differences:
        return result
    for field in differences[0]:
        delta = np.array([r[field] for r in differences])
        if not np.all(np.isfinite(delta)):
            raise ValueError("bad score")
        result[field] = {
            "toward": int(sum(delta > atol)),
            "away": int(sum(delta < -atol)),
            "tie": int(sum(np.abs(delta) <= atol)),
            "mean": float(np.mean(delta)),
            "median": float(np.median(delta)),
        }
    return result
