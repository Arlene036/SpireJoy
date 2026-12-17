"""Paired update diagnostic. Omit only the current ranking gradient."""

import json

import numpy as np
import torch

from v8_model import pack, read_policy
from v9_collect import ROLES, ROOT, weights
from v9_data import pairs
from v9_eval import matched
from v9_train import merge, ppo, prepare, ranking, restore
from v91_audit import write
from v91_collect import OUT, SOURCE, STARTS
from v91_run import MODEL

CONTROL = OUT / "control"


def replay():
    table = json.loads((ROOT / "calibration.json").read_text())
    tasks = [(r, s, OUT / "train" / f"{r}-{s}.gz") for s in STARTS for r in ROLES]
    m, opt = restore(SOURCE)
    groups, menus, totals = prepare(tasks, m, table, STARTS.start)
    primary = json.loads((MODEL / "summary.json").read_text())
    if totals != primary["training"]:
        raise ValueError("sample mismatch")
    grad, info = ranking(m, menus, 0.8)
    stats = ppo(m, groups, 0.8)
    if not all(np.isclose(v, primary["ppo"][k]) for k, v in stats.items()):
        raise ValueError("PPO replay mismatch")
    if info["pairs"] != primary["ranking"]["pairs"]:
        raise ValueError("pair replay mismatch")
    full, opt_full = restore(SOURCE)
    for p, g in zip(full.parameters(), m.parameters(), strict=True):
        p.grad = None if g.grad is None else g.grad.clone()
    merge(full, opt_full, grad)
    expected, _ = restore(MODEL)
    delta = max(
        float((v - expected.state_dict()[k]).abs().max())
        for k, v in full.state_dict().items()
        if v.is_floating_point()
    )
    if delta > 1e-6:
        raise ValueError("failed to replicate the joint update")
    merge(m, opt, {})
    CONTROL.mkdir(exist_ok=True)
    for i, file in enumerate(weights(CONTROL)):
        m.export(file, bool(i), "v91-rank-control")
    return delta, menus


@torch.no_grad()
def comparison(delta, menus):
    files = {
        k: weights(d)
        for k, d in (("V9", SOURCE), ("no_rank", CONTROL), ("V9.1", MODEL))
    }
    nets = {k: read_policy(f[0])[0] for k, f in files.items()}
    totals = {"max_weight_error": delta}
    for role in ROLES:
        data = []
        for r, row, grid in menus:
            if r != role:
                continue
            b = pack([row])
            vals = [net.policy(b)[0].double().numpy() for net in nets.values()]
            for i, j in pairs(grid, 0.8):
                data.append([v[i] - v[j] for v in vals])
        if not data:
            totals[role] = {"pairs": 0}
            continue
        base, control, joint = np.asarray(data).T
        totals[role] = {
            "pairs": len(data),
            "initial_correct": int((base > 0).sum()),
            "no_rank_correct": int((control > 0).sum()),
            "joint_correct": int((joint > 0).sum()),
            "rank_increased_margin": int((joint > control).sum()),
            "median_margin_change_rank_vs_control": float(np.median(joint - control)),
            "median_margin_change_joint_vs_initial": float(np.median(joint - base)),
        }
    for anchor in ("V9", "no_rank"):
        panel = matched(files, CONTROL / (anchor + ".json"), anchor=anchor)
        totals["relative_to_" + anchor] = {r: panel[r]["policies"] for r in ROLES}
    write("control", totals)
    print(totals)


if __name__ == "__main__":
    torch.set_num_threads(4)
    comparison(*replay())
