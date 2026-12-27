"""Recompute probabilities' support diagnostics and replicated value contrasts."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from g26_eval import encode
from g65_panel import paired
from g73_play import BASE, KEYS, PRE, STEPS, schedule
from v8_collect import digest


def measure(r, variant):
    n = r["options"]
    v = np.asarray(r["values"])
    if (
        n < 2
        or v.shape != (2 * n, 6)
        or not np.isfinite(v).all()
        or not 0 <= r["chosen"] < n
        or not np.isin(v[:, 0], (0, 1)).all()
        or not np.isin(v[:, 4], (0, 1, 2, 3)).all()
        or not np.isin(v[:, 2], (0, 1, 2)).all()
        or not ((0 <= v[:, [1, 3, 5]]) & (v[:, [1, 3, 5]] <= 1)).all()
    ):
        raise ValueError("malformed menu")
    w, j, _, _, entered, local = v.reshape(2, n, 6).transpose(2, 0, 1)
    q = (w + j) / 2
    if variant == "win":
        q = w
    elif variant == "future":
        q = (2 * j + w + local) / 4
    stats = Counter(
        menus=1,
        options=n,
        rollouts=2 * n,
        wins=int(w.sum()),
        varied=int(np.ptp(q.mean(0)) > 1e-8),
        win_varied=int(np.ptp(w.mean(0)) > 0),
        local_varied=int(np.ptp(local.mean(0)) > 1e-8),
        complete=int(np.all(entered == 3)),
        reached3=int(np.sum(entered == 3)),
    )
    for i, k in combinations(range(n), 2):
        d = q[:, i] - q[:, k]
        stats["pairs"] += 1
        if np.min(np.abs(d)) <= 1e-8:
            stats["ties"] += 1
        elif d[0] * d[1] > 0:
            stats["agree"] += 1
        else:
            stats["reverse"] += 1
    top = np.isclose(q, q.max(1, keepdims=True), rtol=0, atol=1e-12)
    lift = top / top.sum(1, keepdims=True) - 1 / n
    gains = {
        k: float((lift * arr).sum(1).mean())
        for k, arr in (
            ("fit", q),
            ("replicate", q[::-1]),
            ("joy", j[::-1]),
            ("local", local[::-1]),
        )
    }
    return stats, gains


def single_stream(r):
    return {
        **{k: v for k, v in r.items() if k not in ("values", "options")},
        "values": [v[:5] for v in r["values"][: r["options"]]],
    }


def summarize(rows, variant, plan):
    if len(rows) != STEPS - PRE:
        raise ValueError("wrong batch count")
    metrics = Counter()
    by = {}
    pressure = Counter()
    gains = []
    for i, b in enumerate(rows, PRE):
        expected = {(h, s): (k, p) for h, s, k, p, t in plan[i] if t == "10"}
        counts = Counter()
        for r in b["outcomes"]:
            h, s = r["hero"], r["opening"]
            kind, cut = expected.pop((h, s))
            if r["phase"] != kind or (cut and (r["act"] != 2 or r["at"] != len(cut))):
                raise ValueError("wrong prefix")
            stats, g = measure(r, variant)
            counts.update(stats)
            gains.append(g)
            by.setdefault(h + "/" + kind, Counter()).update(stats)
        aux = b["paired_draft"]
        if (
            b["step"] != i + 1
            or b["objective"] != variant
            or any(k == "second" for k, p in expected.values())
            or counts["pairs"] != aux["pairs"]
            or counts["agree"] != aux["consistent"]
            or counts["options"]
            != sum(v.get("draft_options", 0) for v in b["cells"].values())
            or counts["win_varied"] != b["credit"].get("draft_win_varies", 0)
            or counts["varied"] != b["credit"].get("draft_varies", 0)
            or aux["rare"] != b["credit"].get("draft_rare", 0)
        ):
            raise ValueError(("inconsistent replications", variant, i, counts, aux))
        metrics.update(counts)
        pressure.update(aux)
    return {
        "total": metrics,
        "by_origin": by,
        "pressure": pressure,
        "gain": {k: paired([v[k] for v in gains]) for k in gains[0]},
    }


def main():
    prior = Path("runs/g72/full/train.jsonl")
    if (
        digest(prior)
        != json.loads(Path("results/graph72.json").read_text())["training"]["full"][
            "history"
        ]
    ):
        raise ValueError("changed control")
    reference = json.loads(prior.open().readline())["outcomes"]
    plan = schedule()
    out = {"source": digest(Path(__file__)), "control": digest(prior)}
    for k in KEYS:
        path = BASE / k / "train.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        if k not in ("win", "bare"):
            if [single_stream(r) for r in rows[0]["outcomes"]] != reference:
                raise ValueError("first stream mismatch")
            if out.setdefault("first", rows[0]["outcomes"]) != rows[0]["outcomes"]:
                raise ValueError("different first paired returns")
        out[k] = {"history": digest(path), **summarize(rows, k, plan)}
    out.pop("first")
    Path("results/graph73-windows.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
