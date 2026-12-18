"""Measure effective residual size after both gate and projection, on identical offers."""

from pathlib import Path

import numpy as np

from g7_fit import features
from g8_collect import OUT, ROLES, write
from g8_run import policy
from kg_panel import fixed

DEST = Path("results/graph8-strength.json")


def ratios(x, r):
    # RMS(h + shift - h) / RMS(h), for nonzero hidden states.
    gate = np.asarray(r.get("gate", [0.0] * 20))
    amplitude = 1 + np.tanh(x @ gate[:10] + (x - x.mean(1, keepdims=True)) @ gate[10:])
    gain = r["scale"] * amplitude
    norm = np.sqrt(np.mean((x @ np.asarray(r["projection"])) ** 2, -1))
    return gain, norm, gain * norm


def main():
    rows = list(fixed())
    x = np.stack([features(d, r["opts"], r["act"]) for _, _, _, r, d, _ in rows])
    roles = np.array([row[0] for row in rows])
    used = x.any(-1)
    z = dict(np.load(OUT / "fixed.npz"))
    result = {}
    for k in ["start", "win", "joy", "gate", "boost", "ramp", "ramp_off"]:
        g, n, r = ratios(x, policy(k))
        if np.any(r[~used]) or (k == "ramp_off" and np.any(r)):
            raise ValueError("nonzero null input")
        if k == "gate" and not np.allclose(g[used], z["gain"][used], atol=1e-5):
            raise ValueError("gate export drift")
        stats = result[k] = {}
        for role in [*ROLES, "all"]:
            idx = used.copy()
            if role != "all":
                idx[roles != role] = False
            data = stats[role] = {"connected_offers": int(idx.sum())}
            for t, m in zip(
                ["gain", "projection_rms", "residual_ratio"], [g, n, r], strict=True
            ):
                data[t] = np.quantile(m[idx], [0.1, 0.5, 0.9]).tolist()
        print(
            k,
            stats["all"]["connected_offers"],
            [round(m[1], 5) for m in list(stats["all"].values())[1:]],
        )
    write(DEST, result)


if __name__ == "__main__":
    main()
