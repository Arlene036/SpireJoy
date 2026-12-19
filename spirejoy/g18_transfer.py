"""Did the frozen Stage I residual correct costly graph recommendations?

Use unseen Stage II menus only. Precompute scores for all actions without
reading their outcomes. Every arm then uses the same full-support payoff matrix.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_model import signal
from g15_probe import choices, inputs
from g16_conflict import change
from g17_run import ACTORS, relation
from g18_collect import OUT, ROLES, TRAIN, WEIGHT, choose, digest, read, write
from g18_data import manifest, receipt
from v9_data import decode


def forecasts(raw, learned, full, u, valid):
    # Greedy normalization adds a common offset to all mapped entries.
    # Recover the *stochastic* distributions by preserving the raw mapped mass.
    delta = (learned - raw) * valid
    if valid.sum() > 1:
        gaps = (full - learned - WEIGHT * u)[valid]
        if np.ptp(gaps) > 2e-4:
            raise ValueError("prior mismatch")
    scores = {}
    probs = {}
    for k, shift in (
        ("off", 0 * u),
        ("prior", WEIGHT * u),
        ("full", delta + WEIGHT * u),
        ("learned", delta),
    ):
        probs[k] = change(raw, shift, valid, 1.0)[1]
        adjusted = raw.copy()
        if valid.any():
            v = (raw + shift)[valid]
            adjusted[valid] = v + raw[valid].max() - v.max()
        scores[k] = adjusted
    for k, ref in (("learned", learned), ("full", full)):
        np.testing.assert_allclose(scores[k], ref, atol=2e-4, rtol=0)
    return probs, scores


def panel():
    wait_for(receipt("guide"))
    inputs_hash = json.loads((OUT / "guide/inputs.json").read_text())
    meta, menus, tags, xs = [], [], [], []
    for s in TRAIN:
        for h in ROLES:
            path = OUT / f"guide/{h}-{s}.gz"
            f = path.with_suffix(".bin")
            if inputs_hash[path.stem][:2] != [digest(path), digest(f)]:
                raise ValueError("different prefix")
            g = read(path)[0]
            roots = choose(g, h, s)
            states = {r["index"]: r for r in decode(f) if r["index"] in roots}
            for p, r in zip(g["picks"], g["kg"], strict=True):
                idx = p[-1]
                if idx in roots:
                    row = states[idx]
                    if row["dtype"] != 10 or row["a"] != p[3] or r[0] != idx:
                        raise ValueError("wrong state")
                    meta.append((row, np.zeros_like(row["logits"])))
                    menus.append((r[1], p[2], p[0]))
                    xs.append(np.array(r[4]))
                    tags.append((s, h, idx))
    pair = inputs(meta, menus)
    spec = relation("guide")
    on = choices(pair, "guide", ["off", "full"], actors=ACTORS, relation=spec)
    learned = choices(
        pair, "guide", ["full"], actors=ACTORS, relation={**spec, "lambda": 0.0}
    )["full"]
    out = {}
    for i, (s, h, idx) in enumerate(tags):
        valid = np.array(
            [t == 17 and str(v) in graph()["targets"] for t, v in menus[i][1]]
        )
        out[s, h, idx] = forecasts(
            on["off"][i].astype(float), learned[i], on["full"][i], signal(xs[i]), valid
        )
    return out


def test(probs, scores, y):
    out = Counter()
    for left, right in (
        ("prior", "off"),
        ("full", "prior"),
        ("full", "off"),
        ("learned", "off"),
    ):
        tag = f"{left}-{right}"
        d = probs[left] - probs[right]
        i, j = int(np.argmax(scores[left])), int(np.argmax(scores[right]))
        out[tag + "-changes"] = int(i != j)
        out[tag + "-tv"] = 0.5 * abs(d).sum()
        for col, key in ((0, "win"), (2, "pay")):
            values = y[:, :, col]
            out[tag + "-" + key] = float((values @ d).mean())
            out[tag + "-top-" + key] = float((values[:, i] - values[:, j]).mean())
    out["menus"] = 1
    a, b, c = (int(np.argmax(scores[k])) for k in ("off", "prior", "full"))
    out["reverted"] = int(a != b and c == a)
    return out


def summarize(rows):
    keys = sorted(set().union(*rows))
    m = np.array([[r[k] for k in keys] for r in rows])
    n = len(rows)
    draws = m[np.random.default_rng(1881).integers(n, size=(5000, n))].sum(1)
    data = dict(zip(keys, np.vstack([m.sum(0), draws]).T, strict=True))

    def divide(x, den):
        a = data[den]
        if not a[0]:
            return None
        both = a[1:] > 0
        return [
            float(x[0] / a[0]),
            *np.quantile(x[1:][both] / a[1:][both], [0.025, 0.975]).tolist(),
        ]

    return {
        k: int(v[0])
        if k in ("menus", "reverted") or k.endswith("-changes")
        else divide(v, k.split("-top-")[0] + "-changes" if "-top-" in k else "menus")
        for k, v in data.items()
    }


def main():
    import torch

    torch.set_num_threads(1)
    predictions = panel()
    result = {}
    for k in ("guide", "stale"):
        wait_for(receipt(k))
        if manifest(k) != json.loads(receipt(k).read_text())["inputs"]:
            raise ValueError("inconsistent records")
        labels = json.loads((OUT / k / "labels.json").read_text())
        grouped = {h: defaultdict(Counter) for h in (*ROLES, "all")}
        for (s, h, i), (p, z) in predictions.items():
            y = np.asarray(labels[f"{h}-{s}"]["roots"][str(i)])
            row = test(p, z, y)
            for j in (h, "all"):
                grouped[j][s].update(row)
        result[k] = {j: summarize(list(d.values())) for j, d in grouped.items()}
        print(k, result[k]["all"], flush=True)
    write(Path("results/graph18-transfer.json"), result)


if __name__ == "__main__":
    main()
