"""Effect of changing only the parent's first pick, using all paired continuations.

Roots include one high-conflict and one other random reward per opening. They
are diagnostics on the training distribution. The policy for the rest of each
run always has the same graph. No score here is read by the optimizer.
"""

import json
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix
from g15_model import signal
from g21_collect import BASE, ROLES, ROOT, TRAIN, read, write
from g21_collect import OUT as PREV
from g22_data import SAMPLES, validate
from g22_reward import SCORES, scores
from g22_signal import cluster
from kg_report import Pulse, mesh_observe, strip, thin

TRIALS = (("on", "off"), ("heavy", "on"), ("prior", "off"), ("on", "learned"))
COLUMNS = ["W", "JoyRM17", "rank", "high"]


def choices(opts, raw, x, z, targets, weight):
    mapped = np.asarray([k == 17 and str(v) in targets for k, v in opts])
    off = int(np.argmax(raw))
    v = weight * signal(np.asarray(x))

    def winner(t):
        # Only a within-group order matters in the greedy limit.
        if not mapped[off]:
            return off
        return int(np.argmax(np.where(mapped, t, -np.inf)))

    return {
        "off": off,
        "on": winner(z),
        "heavy": winner(z + v),
        "prior": winner(raw + v),
        "learned": winner(z - v),
    }


def highlights(games, pulse, shape):
    result = {i: np.full(d, np.nan) for i, d in shape.items()}
    for g in games:
        i, _, r, a, _ = g["fork"]
        if not r:
            continue
        if np.isfinite(result[i][r - 1, a]):
            raise ValueError("duplicate")
        high = 0
        if g["won"]:
            core = thin(
                mesh_observe.strip(
                    strip({k: v for k, v in g.items() if k not in ("kg", "fork")})
                )
            )
            high = pulse.target(core) >= pulse.reference["cut"]
        result[i][r - 1, a] = float(high)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("missing evidence")
    return result


def collect(h, train, greedy, ref, targets, weight):
    pulse = Pulse(h)
    panels = []
    for s in TRAIN:
        key = f"{h}-{s}"
        src = key + ".gz"
        g, *old = read(PREV / "start" / src)
        natural, *new = read(SAMPLES / src)
        if g != natural:
            raise ValueError("prefix")
        ys = {int(i): scores([*y, greedy[key][i]], ref) for i, y in train[key].items()}
        high = highlights([*old, *new], pulse, {i: y.shape[:2] for i, y in ys.items()})
        menus = {}
        for p, q in zip(g["picks"], g["kg"], strict=True):
            i, _, _, raw, x, z = q
            if len(z) < 2:
                continue
            priority = float(np.max(signal(np.asarray(x)) * (1 - np.exp(mix(z, 0)))))
            menus[i] = (priority, choices(p[2], raw, x, z, targets, weight), p[2])
        first = max(menus, key=lambda i: menus[i][0])
        if first not in ys or len(ys) != 2:
            raise ValueError("panel selection")
        row = []
        for i in [first, next(j for j in ys if j != first)]:
            _, picks, opts = menus[i]
            y = np.concatenate((ys[i], high[i][..., None]), axis=-1)
            if np.any(y[..., 3] > y[..., 0]):
                raise ValueError("high without win")
            row.append((picks, opts[picks["off"]][0] == 18, y))
        panels.append(row)
    return panels


def summary(rows, stream):
    out = {"menus": len(rows), "skip": sum(int(skip) for _, skip, _ in rows)}
    for a, b in TRIALS:
        changes = [
            v[stream, p[a]] - v[stream, p[b]] for p, _, v in rows if p[a] != p[b]
        ]
        section = out[a + "-" + b] = {"changes": len(changes)}
        if changes:
            section["difference_per_change"] = cluster([d.mean(0) for d in changes])
            z = np.concatenate(changes, axis=0)
            section["win_conversions"] = [int(np.sum(z[:, 0] == i)) for i in (1, -1)]
            section["high_conversions"] = [int(np.sum(z[:, 3] == i)) for i in (1, -1)]
    return out


def main():
    validate()
    train, greedy = [
        json.loads((SAMPLES / (q + ".json")).read_text()) for q in ("train", "greedy")
    ]
    ref = json.loads(SCORES.read_text())
    targets = graph()["targets"]
    weight = json.loads((ROOT / BASE / "relation.json").read_text())["lambda"]
    result = {"columns": COLUMNS, "lambda": weight}
    for h in ROLES:
        rows = collect(h, train, greedy, ref[h], targets, weight)
        result[h] = {}
        for i, group in enumerate(["priority", "other"]):
            block = [r[i] for r in rows]
            result[h][group] = {
                name: summary(block, z)
                for name, z in [("sample", slice(0, 8)), ("greedy", slice(8, 9))]
            }
            print(h, group, result[h][group]["sample"]["on-off"], flush=True)
    write(Path("results/graph22-counter.json"), result)


if __name__ == "__main__":
    main()
