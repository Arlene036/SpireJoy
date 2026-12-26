"""On held-out menus only, remove skip and isolate within-card graph association."""

import json

import numpy as np

from g26_eval import HEROES
from g40_design import OUT
from g40_menus import lock
from g41_report import save


def slope(f, y):
    denom = f @ f
    return float((f @ y) / denom) if denom > 1e-9 else None


def partial(menus, prior, now):
    rows = []
    for m, p, q in zip(menus, prior, now, strict=True):
        if not np.array_equal(p[1]["edge"], q[1]["edge"]):
            raise ValueError("different graph")
        idx = [i for i, (a, _) in enumerate(m["opts"]) if a == 17]
        if len(idx) < 2:
            continue
        ids = [m["opts"][i][1] for i in idx]
        rows.append((ids, p[1]["edge"][idx], (q[0]["raw"] - p[0]["raw"])[idx]))
    all_ids = {v for ids, _, _ in rows for v in ids}
    columns = {v: i for i, v in enumerate(sorted(all_ids))}
    eye = np.eye(len(columns))

    def center(a):
        return a - a.mean(0)

    x = np.vstack([center(eye[[columns[i] for i in ids]]) for ids, _, _ in rows])
    g = np.concatenate([center(f) for _, f, _ in rows])
    y = np.concatenate([center(d) for _, _, d in rows])
    f = g - x @ np.linalg.lstsq(x, g, rcond=None)[0]
    return {
        "menus": len(rows),
        "options": len(y),
        "unique": len(columns),
        "residual_fraction": float(f @ f / (g @ g)) if g @ g > 1e-9 else None,
        "excluding_skip": slope(g, y),
        "after_card_effect": slope(f, y),
    }


def main():
    import torch

    from g35_stage_audit import state
    from g40_fixed import readout
    from g41_eval import POLICIES
    from g41_resume import make

    data = json.loads((OUT / "panel.json").read_text())
    if any(data[k] != v for k, v in lock().items()):
        raise ValueError("panel changed")
    net, _ = make()

    def reads(key, h):
        net.load_state_dict(state(POLICIES[key]))
        return readout(net.eval(), data[h], False)

    result = {}
    with torch.no_grad():
        for h in HEROES:
            base = reads("joy41", h)
            result[h] = {
                k: partial(data[h], base, reads(k, h))
                for k in ("strict41", "fade41", "hold41")
            }
    save("-context", result)


if __name__ == "__main__":
    main()
