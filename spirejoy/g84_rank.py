"""Check readout skill on replicated continuations, excluding the selection stream."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g73_probe import summarize
from g81_alignment import leaders, mass
from g83_train import SAVES, read_net
from g84_gate import actor, panel, predict
from g84_play import KEYS, home, stamp
from g84_policy import TEMP
from v8_collect import digest


def soft(x):
    a = np.exp((x - x.max()) / TEMP)
    return a / a.sum()


def observations(y, p, card):
    """Each menu has equal weight within each eligible contrast."""
    if y.shape != (2, len(p)) or not np.isclose(p.sum(), 1):
        raise ValueError("incomplete streams")
    i, j = np.triu_indices(len(p), 1)
    d = y[:, i] - y[:, j]
    stable = (d[0] * d[1] > 0) & (np.abs(d).min(0) > 1.0e-8)
    match = 0.5 + 0.5 * np.sign(p[i] - p[j]) * np.sign(d[0])
    cc = card[i] & card[j]
    out = {"stable": int(stable.sum()), "pairs": len(i)}
    for tag, subset in (
        ("all", stable),
        ("cards", stable & cc),
        ("gate", stable & ~cc),
    ):
        out[tag] = float(match[subset].mean()) if subset.any() else None
    out["gain"] = float((p - 1 / len(p)) @ y.mean(0))
    return out


def analysis(h):
    data = panel(h)
    arms = ("full", "strict", "off", "control", "bare", "win", "boost")
    probs = {a: predict(actor(a), data) for a in arms}
    readout = {a: [] for a in arms}
    split = []
    relevant = []
    checks = []
    for i, (r, row) in enumerate(data):
        take = np.array(r["take"])
        y = np.array(r["returns"])[:, :, :2].mean(2)
        for a in arms:
            readout[a].append(observations(y, probs[a][i], take))
        # Test the proxy label generator itself on a different continuation.
        d = np.stack([soft(z) for z in y]) - 1 / y.shape[1]
        split.append(
            {
                "same": float((d * y).sum(1).mean()),
                "held": float((d * y[::-1]).sum(1).mean()),
            }
        )
        if np.ptp(np.array(r["bias"])[take]) > 1e-6:
            best, other = leaders(r["bias"], take)
            relevant.append((i, best, other))
            gaps = y[:, best].mean(1) - y[:, other].mean(1)
            checks.append(
                {
                    "adv": float(gaps.mean()),
                    "same_up": float((gaps > 1e-8).all()),
                    "same_down": float((gaps < -1e-8).all()),
                }
            )
    diff = {}
    for a, b in (("off", "control"), ("full", "strict"), ("full", "off")):
        diff[a + "-" + b] = summarize(
            [
                {
                    k: x[k] - z[k] if x[k] is not None else None
                    for k in ("all", "cards", "gate", "gain")
                }
                for x, z in zip(readout[a], readout[b], strict=True)
            ]
        )
    trend = {}
    for k in KEYS:
        trend[k] = {}
        for n in SAVES:
            net = read_net(home(k) / f"step{n}")
            net.edges.zero_()
            p = predict(net, data)
            trend[k][n] = np.asarray([mass(t, o, p[i]) for i, t, o in relevant])
    if not relevant or any(
        not np.allclose(t[0], trend["full"][0], atol=1e-6) for t in trend.values()
    ):
        raise ValueError("no comparable graph interventions")
    return {
        "n": len(data),
        "pair_counts": {
            k: sum(r[k] for r in readout["full"]) for k in ("stable", "pairs")
        },
        "ranking": {k: summarize(v) for k, v in readout.items()},
        "delta": diff,
        "teacher": summarize(split),
        "graph": summarize(checks),
        "relative_mass": {
            a: {str(n): paired(v) for n, v in t.items()} for a, t in trend.items()
        },
        "transfer": {
            str(n): paired(trend["full"][n] - trend["bare"][n]) for n in SAVES
        },
    }


def main():
    torch.set_num_threads(1)
    report = {
        "panel": digest(Path("results/graph84-panel.json")),
        "code": digest(Path(__file__)),
        "sources": {k: stamp(k) for k in KEYS},
        "heroes": {h: analysis(h) for h in HEROES},
    }
    Path("results/graph84-rank.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
