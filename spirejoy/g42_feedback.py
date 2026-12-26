"""Policy sensitivity on frozen menus, using external rollouts only. No model updates."""

import json
from statistics import median

import numpy as np

from g26_eval import HEROES
from g40_design import OUT
from g40_menus import lock
from g42_eval import POLICIES
from g42_report import save


def gradients(q, p):
    # At the on-policy point the PPO clip is inactive. This is the ascent
    # direction for one menu before the common loss scale and network Jacobian.
    return p * (q - q @ p)


def probe(menus, rows):
    sets = {"skip": [], "card": []}
    for menu, record in zip(menus, rows, strict=True):
        p = record[1]["p"]
        v = np.asarray(menu["values"])[1:]
        q = 0.5 * (v[:, :, 2] + v[:, :, 5])
        if v.shape[0] != 4 or not np.isclose(p.sum(), 1):
            raise ValueError("incorrect action or stream count")
        top = p.argmax()
        better = (q > q[:, top, None] + 1e-9).all(axis=0)
        g = gradients(q.mean(0), p)
        for ix in np.flatnonzero(better):
            group = "skip" if menu["opts"][ix][0] == 18 else "card"
            # Record both signs of the ascent direction. A different candidate
            # can raise the policy-weighted mean above both compared choices.
            sets[group].append(
                (float(p[ix]), float(g[ix]), float(np.mean(q[:, ix] - q[:, top])))
            )
    return {
        key: {
            "actions": len(v),
            "positive": sum(b > 0 for _, b, _ in v),
            "median_probability": median(a for a, _, _ in v) if v else None,
            "median_abs_derivative": median(abs(b) for _, b, _ in v) if v else None,
            "median_return_gap": median(c for _, _, c in v) if v else None,
        }
        for key, v in sets.items()
    }


def main():
    from g35_stage_audit import state
    from g40_fixed import readout
    from g41_resume import make
    from g42_eval import lock as actor_lock

    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("panel changed")
    net, _ = make()
    results = {}
    for k in ("joy42", "strict42", "parent42", "joint42"):
        actor_lock(k)
        net.load_state_dict(state(POLICIES[k]))
        results[k] = {
            h: probe(panel[h], readout(net.eval(), panel[h], False)) for h in HEROES
        }
    save("-feedback-scale", results)


if __name__ == "__main__":
    main()
