"""Does a single observed terminal advantage survive a second continuation?"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g116_decisions import RESULT, SIZE, START, collect
from v8_collect import digest

OUT = Path("results/graph116-consistency.json")


def best(y):
    # Do not break ties by action order.
    top = y == y.max()
    return top / top.sum()


def held(y):
    """Select a distribution on one independent continuation and score on the other."""
    if (
        y.ndim != 3
        or y.shape[0] != 2
        or y.shape[2] != 5
        or y.shape[1] < 2
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected two complete continuation matrices")
    w, j, focus, reward, next3 = y.transpose(2, 0, 1)
    if not np.allclose((w + focus) / 2, reward):
        raise ValueError("unexpected signal")
    scores = {"mean": (w + j) / 2, "focus": reward}
    result = {}
    laws = {}
    for k, z in scores.items():
        p = np.stack([best(v) for v in z])
        laws[k] = p
        # Uniform on all legal options, including skip, is the within-state reference.
        d = p - 1 / p.shape[1]
        result[k] = {
            "observed_gain": float((d * z).sum() / 2),
            "held_gain": float((d * z[::-1]).sum() / 2),
            "held_three": float((d * next3[::-1]).sum() / 2),
            "held_j": float((d * j[::-1]).sum() / 2),
            "agreement": float(p[0] @ p[1]),
            "chance": 1 / p.shape[1],
        }
    cross = np.abs(laws["mean"] - laws["focus"]).sum() / 4
    result["contrast"] = {
        "tv": float(cross),
        **{k: result["focus"][k] - result["mean"][k] for k in ("held_j", "held_three")},
    }
    return result


def stop_diagnostic(item):
    """Contrast two stop labels without changing take probability or fitting on outcomes."""
    probs = np.asarray(item["p"], float)
    out = np.asarray(item["outcomes"], float)
    n = out.shape[1]
    skip = item["stop"]
    if (
        out.shape != (2, n, 5)
        or probs.shape != (3, n)
        or not 0 <= skip < n
        or n < 3
        or not np.isfinite(probs).all()
        or not np.isfinite(out).all()
        or (probs < 0).any()
        or np.ptp(probs[:, skip]) > 1e-7
        or not np.allclose(probs.sum(1), 1)
    ):
        raise ValueError("incomplete intervention")
    card = np.arange(n) != skip
    q = probs[1, card]
    if q.sum() <= 0:
        raise ValueError("no mass for taking")
    q = q / q.sum()
    reward = out[:, :, 3]
    mean = reward[:, skip] - reward[:, card].mean(1)
    pi = reward[:, skip] - reward[:, card] @ q

    def sign(gap):
        return np.where(abs(gap) > 1e-5, np.sign(gap), 0)

    decided = sign(pi)
    return {
        "skip": float(probs[1, skip]),
        "vs_uniform": float(mean.mean()),
        "vs_policy": float(pi.mean()),
        "shift": float(pi.mean() - mean.mean()),
        "label_flips": float((sign(mean) * decided < 0).mean()),
        "clear_stop": int((decided > 0).all()),
        "clear_take": int((decided < 0).all()),
        "reversed": int(decided.prod() < 0),
        "held_gain": float(
            ((decided > 0).astype(float) - probs[1, skip]) @ pi[::-1] / 2
        ),
    }


def sensitivity(p):
    """Contrast adjacent gains, keeping the same menus and skip probability."""
    p = np.asarray(p, float)
    if p.ndim != 2 or p.shape[0] != 3 or not np.isfinite(p).all():
        raise ValueError("bad policy sweep")
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("bad probabilities")
    result = {}
    for i, key in enumerate(("full-off", "boost-full")):
        a, b = p[i : i + 2]
        result[key] = {
            "changed": int(a.argmax() != b.argmax()),
            "tv": float(abs(a - b).sum() / 2),
            "peak_delta": float(b.max() - a.max()),
        }
    return result


def report():
    source = json.loads(RESULT.read_text())
    meta = source["meta"]
    result = {"source": digest(RESULT), "script": digest(Path(__file__))}
    for h in HEROES:
        data = [collect((h, s, meta)) for s in range(START, START + SIZE)]
        rows = [
            held(np.asarray(row["outcomes"])) for row in data if row["status"] == "ok"
        ]
        if not rows or len(rows) != source[h]["eligible"]:
            raise ValueError("mismatched draft interventions")
        stops = [stop_diagnostic(x) for x in data if x["status"] == "ok"]
        sweeps = [sensitivity(x["p"]) for x in data if x["status"] == "ok"]
        result[h] = {
            "sensitivity": {
                k: {
                    "changed": sum(r[k]["changed"] for r in sweeps),
                    "tv": paired([r[k]["tv"] for r in sweeps]),
                    "peak_delta": paired([r[k]["peak_delta"] for r in sweeps]),
                }
                for k in source[h]["contrasts"]
            },
            "n": len(rows),
            "stop": {k: paired([x[k] for x in stops]) for k in stops[0]},
            **{
                group: {k: paired([row[group][k] for row in rows]) for k in first}
                for group, first in rows[0].items()
            },
        }
    return result


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
