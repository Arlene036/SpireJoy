"""Check skip selectivity against frozen continuations. Every outcome stays held out."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, identity
from g33_fixed import interval, prob
from g35_stage_audit import state
from g36_eval import POLICIES, lock
from g36_fixed import OUT, Scratch, readout
from g36_menus import lock as panel_lock
from g36_report import save
from v8_collect import digest


def split_gap(p, good):
    if not good.any() or good.all():
        return None
    rng = np.random.default_rng(3616)

    def sample(v):
        return v[rng.integers(0, len(v), size=(5000, len(v)))].mean(1)

    d = sample(p[good]) - sample(p[~good])
    return [
        float(p[good].mean() - p[~good].mean()),
        *np.quantile(d, [0.025, 0.975]).tolist(),
    ]


def measure(menus, records):
    if not all([a for a, _ in row["opts"]] == [17, 17, 17, 18] for row in menus):
        raise ValueError("expected three cards and a final skip")
    values = np.asarray([m["values"][1:] for m in menus])
    returns = 0.5 * (values[:, :, :, 2] + values[:, :, :, 5])
    diff = returns[:, :, -1] - returns[:, :, :3].mean(2)
    advantage = diff.mean(1)
    positive = advantage > 1e-9
    neg = advantage < -1e-9
    q = returns.mean(1)
    p = np.stack([r[1]["p"] for r in records])
    score = (p * q).sum(1)
    if not np.allclose(score, [r[1]["value"][0] for r in records]):
        raise ValueError("different action value")
    teacher = np.stack([prob(r / 0.025) for r in q])
    return {
        "higher": int(positive.sum()),
        "lower": int(neg.sum()),
        "all_four": int((diff > 1e-9).all(1).sum()),
        "skip_gap": split_gap(p[positive | neg, -1], positive[positive | neg]),
        "higher_skip": interval(p[positive, -1]),
        "lower_skip": interval(p[neg, -1]),
        "bits": interval(-(p * np.log2(p.clip(min=1e-20))).sum(1)),
        "soft_target_bits": interval(
            -(teacher * np.log2(teacher.clip(min=1e-20))).sum(1)
        ),
        "vs_uniform": interval(score - q.mean(1)),
        "vs_own_constant_skip": interval(
            (p[:, -1] - p[:, -1].mean())
            * (
                q[:, -1]
                - (q[:, :3] * (p[:, :3] / p[:, :3].sum(1, keepdims=True))).sum(1)
            )
        ),
    }


def main():
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in panel_lock().items()):
        raise ValueError("wrong panel")
    data = {"source": digest(Path(__file__)), "models": {}}
    for k, path in POLICIES.items():
        if lock(k)["model"] != identity(path):
            raise ValueError("wrong model")
        net = Scratch()
        net.load_state_dict(state(path))
        data["models"][k] = identity(path)
        for h in HEROES:
            data.setdefault(h, {})[k] = measure(
                panel[h], readout(net.eval(), panel[h], k == "pre")
            )
    save("-probe", data)


if __name__ == "__main__":
    main()
