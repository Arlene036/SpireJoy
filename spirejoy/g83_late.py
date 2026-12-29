"""Measure actual policy shifts on the same final Act 2 draft, holding all later decisions fixed in distribution."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g83_draft import METRICS, R, evaluate_choices, inputs, trial
from g83_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

PANEL = BASE / "late"
SOURCE = Path("results/graph83-draft.json")
KEYS = ("base", "prior", "win", "strict", "full", "bare", "off", "boost")


def replay(job):
    (h, s, _, path, _), ref = job
    if (h, s, "ok") != (ref["hero"], ref["opening"], ref["status"]):
        raise ValueError("mismatched menu")
    dest = PANEL / f"{h}-{s}.npz"
    at = max(i for i, t in enumerate(path) if t[0] == 10 and t[2] > 1)
    c, e = settings("prior", h, s, False)
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "reward"
        c[5:7] = ["sweep", p, str(at)]
        e.update(
            SPIRE_PREFIX62=encode(path[:at]),
            SPIRE_FORK53="10",
            SPIRE_REPS53=str(R + 1),
            SPIRE_TRAIL54="1",
        )
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        snap = next(x for x in decode(p) if x["index"] == at)
    snap["edge"] = next(m[4] for m in g["kg"] if m[0] == at)
    n = snap["n_classes"]
    if (
        g["trace54"][:at] != path[:at]
        or ref["options"] != n
        or [a["fork"] for a in arms]
        != [[at, 2, u, i, n] for u in range(R + 1) for i in range(n)]
    ):
        raise ValueError("mismatched fork")
    start = offset(g, at, False)
    y = np.array([trial(a, start) for a in arms[n:]]).reshape(R, n, len(METRICS))
    z = snap["logits"]
    p = np.exp(z - z.max())
    if evaluate_choices(y, p / p.sum()) != ref["out"]:
        raise ValueError("different trial results")
    np.savez_compressed(dest, outcomes=y, **snap)
    return dest.name, digest(dest)


def collect(n):
    PANEL.mkdir(exist_ok=True)
    refs = BASE / "draft.jsonl"
    if json.loads(SOURCE.read_text())["log"] != digest(refs):
        raise ValueError("changed reference")
    jobs = list(
        zip(inputs(), map(json.loads, refs.read_text().splitlines()[1:]), strict=True)
    )
    with ThreadPoolExecutor(n) as pool:
        hashes = dict(pool.map(replay, jobs))
    (PANEL / "manifest").write_text(
        encode(
            {"records": hashes, "code": digest(Path(__file__)), "draft": digest(SOURCE)}
        )
    )


def estimate(y, p, counts):
    # Score all combinations of one or three streams on a separate stream,
    # with uniform weights for tied leaders and equal weight for menus.
    from itertools import combinations

    out = {}
    for k, vals in (
        ("boss", y[:, :, 0]),
        ("joint", y[:, :, 2] + y[:, :, 4]),
        ("bonus", y[:, :, 2] + y[:, :, 4] + 0.1 * y[:, :, 0]),
    ):
        for m in counts:
            gaps = []
            for held in range(len(y)):
                for fit in combinations([i for i in range(len(y)) if i != held], m):
                    v = vals[list(fit)].mean(0)
                    best = np.isclose(v.max(), v, rtol=0, atol=1e-10)
                    gaps.append((best / best.sum() - p) @ y[held])
            out[f"{k}{m}"] = np.mean(gaps, axis=0)
    return out


def report():
    import torch

    from g83_gate import actor, predict

    torch.set_num_threads(1)
    info = json.loads((PANEL / "manifest").read_text())
    if info["code"] != digest(Path(__file__)) or info["draft"] != digest(SOURCE):
        raise ValueError("stale inputs")
    doc = {
        "code": info["code"],
        "panel": info["draft"],
        "manifest": digest(PANEL / "manifest"),
        "actors": {k: stamp(k) for k in KEYS},
        "heroes": {},
    }
    with torch.no_grad():
        for hero in HEROES:
            data = []
            for h, s, *_ in inputs():
                if h != hero:
                    continue
                file = PANEL / f"{h}-{s}.npz"
                if digest(file) != info["records"][file.name]:
                    raise ValueError("stale state")
                with np.load(file, allow_pickle=False) as f:
                    item = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}
                data.append((item.pop("outcomes"), item))
            probs = {k: predict(actor(k), data) for k in KEYS}
            groups = []
            for i, (y, r) in enumerate(data):
                z = r["logits"]
                prior = np.exp(z - z.max())
                prior = prior / prior.sum()
                if not np.allclose(prior, probs["prior"][i], rtol=0, atol=5e-6):
                    raise ValueError("unmatched decision")
                d = estimate(y, prior, [1, 3])
                for k in KEYS:
                    d[k] = probs[k][i] @ y.mean(0)
                contrasts = (
                    ("strict", "prior"),
                    ("full", "strict"),
                    ("full", "off"),
                    ("boost", "full"),
                    ("off", "bare"),
                    ("full", "bare"),
                    ("strict", "base"),
                )
                for a, b in contrasts:
                    d[a + "-" + b] = d[a] - d[b]
                for k in ("joint", "bonus", "boss"):
                    d[k + "3-1"] = d[k + "3"] - d[k + "1"]
                d["bonus3-joint3"] = d["bonus3"] - d["joint3"]
                groups.append(d)
            doc["heroes"][hero] = {
                "n": len(data),
                "changes": {
                    a + "-" + b: {
                        "argmax": sum(
                            int(p.argmax() != q.argmax())
                            for p, q in zip(probs[a], probs[b], strict=True)
                        ),
                        "tv": paired(
                            [
                                float(np.abs(p - q).sum() / 2)
                                for p, q in zip(probs[a], probs[b], strict=True)
                            ]
                        ),
                    }
                    for a, b in contrasts
                },
                "outcomes": {
                    k: {
                        v: paired([x[k][j] for x in groups])
                        for j, v in enumerate(METRICS)
                    }
                    for k in groups[0]
                },
            }
    Path("results/graph83-late.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        collect(int(sys.argv[1]))
    else:
        report()
