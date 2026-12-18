"""Separate the effect of a reward change on preferences, margins and greedy choices."""

import json
from collections import Counter
from itertools import combinations

import numpy as np

import canopy_data
import ember_rewards
import junction_data
import tandem_data
from chord_loss import preferences
from junction_data import write
from relay_cache import paths
from replica_probe import scores
from v9_data import decode
from wake_checks import weights
from wake_rewards import ROOT, load


def compare(prior, new, a, b):
    """a and b contain four logits from fits on the two payment tables."""
    c = Counter(menus=1, changed=int(np.argmax(a) != np.argmax(b)))
    p, q = preferences(prior), preferences(new)
    if np.any(abs(q - p) > 1e-8):
        c["shifted"] += 1
    for i, j in combinations(range(4), 2):
        c["pairs"] += 1
        if abs(q[i, j] - 0.5) < 1e-8:
            continue
        d = 1 if q[i, j] > 0.5 else -1
        if abs(p[i, j] - 0.5) < 1e-8:
            group = "resolved"
        elif d * (p[i, j] - 0.5) < 0:
            group = "reversed"
        else:
            continue
        old = d * (a[i] - a[j])
        new_margin = d * (b[i] - b[j])
        c[group] += 1
        c[group + "_moved"] += int(new_margin > old)
        c[group + "_opposed"] += int(old < 0)
        c[group + "_crossed"] += int(old < 0 < new_margin)
        c[group + "_aligned"] += int(new_margin > 0)
    return c


def run():
    import torch

    from v8_model import read_policy

    torch.set_num_threads(1)
    menus = [
        ("original", junction_data.load()),
        ("expanded", canopy_data.load()),
        ("density", tandem_data.load()),
    ]
    y = load()
    prev = ember_rewards.load()
    data = []
    keys = []
    targets = []
    for split, ms in menus:
        for m in ms:
            keys.append((m["key"], m["idx"]))
            hero, seed = m["key"].split("-")
            files, _ = paths("binary", hero, int(seed))
            item = next(r for r in decode(files[1]) if r["index"] == m["idx"])
            data.append(
                {
                    k: v.copy() if isinstance(v, np.ndarray) else v
                    for k, v in item.items()
                }
            )
            wake = np.array(y[split][m["key"]]).reshape(-1, 4)
            targets.append(
                (
                    hero,
                    {
                        "binary": (wake > 0).astype(float),
                        "ember": np.array(prev[split][m["key"]]).reshape(-1, 4),
                        "rules": wake,
                    },
                )
            )
    z = {
        k: scores(read_policy(weights(k)[-1])[0].eval(), data)
        for k in ("rules", "binary", "ember")
    }
    out = {}
    held = json.loads((ROOT / "hold.json").read_text())["groups"]
    for h in held:
        out[h] = {}
        for k in ("binary", "ember"):
            c = Counter()
            for (hero, row), a, b in zip(targets, z[k], z["rules"], strict=True):
                if h in (hero, "overall"):
                    c.update(compare(row[k], row["rules"], a, b))
            if c["changed"] != held[h]["counts"].get(k + "_different", 0):
                raise ValueError("inconsistent menu replay")
            out[h][k] = c
    write(ROOT / "transfer.json", out)
    print(out["overall"])
    sensitivity(keys, z, held["overall"]["metrics"])


def sensitivity(keys, z, ref):
    """Sweep a logit difference without retraining or changing the exported actor."""
    from collections import defaultdict

    from joyrm.wake import WakeRewardModel, thin
    from pulse_reward import Pulse
    from wake_rewards import held

    judge = WakeRewardModel()
    logs = defaultdict(list)
    proxy = {k: Pulse(k) for k in ("Silent", "Ironclad")}
    for k, g in held():
        r = judge.evaluate(g)
        q = proxy[k[0].split("-")[0]]
        logs[k].append(
            [
                int(g["won"]),
                r["reward"],
                int(g["won"] and q.target(thin(g)) >= q.reference["cut"]),
            ]
        )
    if set(logs) != set(keys) or len(keys) != 160:
        raise ValueError("incomplete panel")
    values = np.stack([np.array(logs[k]).reshape(-1, 4, 3).mean(0) for k in keys])
    out = {}
    for tag in ("binary", "ember"):
        base = np.asarray(z[tag])
        top = base.argmax(1)
        fitted = np.asarray(z["rules"])
        out[tag] = {}
        for gain in (0, 1, 2, 4):
            j = (base + gain * (fitted - base)).argmax(1)
            v = values[np.arange(len(j)), j].mean(0)
            if gain <= 1:
                target = ref[tag if gain == 0 else "wake"]
                if not np.allclose(v[:2], [target["win"], target["reward"]]):
                    raise ValueError("panel mismatch")
            out[tag][gain] = {
                "changed": int((top != j).sum()),
                "win": v[0],
                "reward": v[1],
                "high": v[2],
            }
    write(ROOT / "sensitivity.json", out)
    print(out)


if __name__ == "__main__":
    run()
