"""Decision-level interventions at identical natural states. Evaluation only."""

import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g140_natural as prev
import g142_gate as gate
import g144_play as play
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g57_context import soft
from g65_panel import paired
from g111_graph import SOURCE
from g131_events import evidence
from g140_natural import runs, temporal
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


@lru_cache(None)
def params(k):
    return json.loads(
        (
            play.prev.prev.material(k) if k == "constant" else play.material(k)
        ).read_text()
    ).get("gate142")


def nested(row, pick, plain):
    at, _, _, z, e, actual = row
    act, _, options, _, j = pick
    if at != j or plain[0] != j or len(z) != len(options):
        raise ValueError("wrong menu")
    cards = np.array([k == 17 for k, _ in options])
    skip = np.array([k == 18 for k, _ in options])
    w = params("joint")
    p = {
        "both": gate.probabilities(z, e, cards, w),
        "fixed": gate.probabilities(plain[1], e, cards, w),
        "learned": gate.project(z, e, cards, 0),
        "neither": gate.project(plain[1], e, cards, 0),
    }
    error = float(np.max(abs(p["both"] - soft(np.asarray(actual)))))
    if error > 3.0e-6 or (not np.any(e) and not np.array_equal(p["both"], p["fixed"])):
        raise ValueError("graph replay drift")
    return act, cards, skip, p, error


def scaled(k, rows):
    # Reconstruct the effective edges for existing reports. Each gate is held
    # at its observed value while removing the focal bias in that report.
    if k in play.REF:
        return rows
    adjusted = []
    for r in rows:
        ledger = []
        for state, pick in zip(r["context57"], r["picks"], strict=True):
            z, x = state[3:5]
            cards = np.asarray([kind == 17 for kind, _ in pick[2]])
            strength = gate.scale(z, x, cards, params(k))
            if k in ("bare", "input"):
                strength *= 0
            adjusted_x = (strength[:, None] * np.asarray(x)).tolist()
            ledger.append([*state[:4], adjusted_x, state[5]])
        adjusted.append({**r, "context57": ledger})
    return adjusted


def observe(rows, vocab, focus):
    with patch.object(prev, "nested", nested):
        summary = prev.observe(rows, vocab, focus)
    groups = {}
    for r in rows:
        for state, pick, plain in zip(
            r["context57"], r["picks"], r["plain138"], strict=True
        ):
            act, take, _, distributions, _ = nested(state, pick, plain)
            z, x = state[3:5]
            score = np.asarray(x) @ gate.W
            positive = take & (score > 1e-6)
            if not positive.any():
                continue
            gain = gate.scale(z, x, take, params("joint"))
            unit = gate.project(z, x, take, 1)
            scalar = gate.probabilities(z, x, take, params("constant"))
            top = distributions["both"].argmax()
            for name in ("all", str(act)):
                d = groups.setdefault(
                    name, {"menus": 0, "unit_flip": 0, "scalar_flip": 0, "g": []}
                )
                d["menus"] += 1
                d["unit_flip"] += int(unit.argmax() != top)
                d["scalar_flip"] += int(scalar.argmax() != top)
                d["g"].extend(gain[positive].tolist())
    for d in groups.values():
        a = np.asarray(d.pop("g"))
        d.update(
            offers=len(a),
            mean=float(a.mean()),
            sd=float(a.std()),
            quantiles=np.quantile(a, [0.05, 0.5, 0.95]).tolist(),
            above=int((a > 1).sum()),
        )
    summary.pop("alignment")
    summary["scales"] = groups
    return summary


def windows(job):
    k, h, s, sha, whole = job
    p = play.path(k, h, s)
    if digest(p) != sha:
        raise ValueError("trajectory mismatch")
    g = json.loads(zlib.decompress(p.read_bytes()))
    b = g["bosses"]
    scores = [
        scalar(credit(x, limit=window(x, True))[0])
        for x in (b[str(i)] for i in range(len(b)))
    ]
    if abs(sum(scores) / max(len(scores), 1) - whole) > 1e-6:
        raise ValueError("unmatched joy")
    sustain = runs(evidence(b[str(i)], h) for i in range(len(b)))
    if len(scores) < 6:
        return sustain, None
    early, late = sum(scores[:3]) / 3, sum(scores[-3:]) / 3
    return sustain, (early, late, whole)


def main(workers):
    vocab = load_vocab()
    focus = json.loads(SOURCE.read_text())["community"]
    paths = [
        SOURCE,
        Path("g144_natural.py"),
        Path("g142_gate.py"),
        play.material("joint"),
        play.prev.prev.material("constant"),
        Path("g140_natural.py"),
        Path("g92_match.py"),
        Path("joyrm/settled30.py"),
        Path("g131_events.py"),
        Path("g91_receipts.py"),
        Path("g118_receipts.py"),
    ]
    out = {"graph": {}, "windows": {}}
    persistence = {h: {} for h in HEROES}
    with ProcessPoolExecutor(workers) as pool:
        for k in sorted(
            play.NORMAL,
            key=(
                "parent",
                "joint",
                "wide",
                "weak",
                "binary",
                "practice",
                "input",
                "bare",
            ).index,
        ):
            if "--wait" in sys.argv:
                for _ in range(300):
                    if play.file(k).is_file():
                        break
                    time.sleep(5)
            data = play.read(k)
            paths.append(play.file(k))
            out["windows"][k] = {}
            for h in HEROES:
                if k == "joint":
                    out["graph"][h] = observe(data[h], vocab, focus[h])
                jobs = [
                    (k, h, x["opening"], x["event_hash"], x["complete_j"])
                    for x in data[h]
                ]
                raw, points = zip(*pool.map(windows, jobs, chunksize=16), strict=True)
                persistence[h][k] = np.array(raw)
                out["windows"][k][h] = temporal(points)
                print(k, h, out["windows"][k][h]["late_high_only"], flush=True)
    out["sustain"] = {}
    for h, actors in persistence.items():
        out["sustain"][h] = {
            "totals": {k: a.sum(0).tolist() for k, a in actors.items()},
            "contrasts": {
                a + "-" + b: [paired(d) for d in (actors[a] - actors[b]).T]
                for a, b in play.PAIRS
            },
        }
    out["source"] = {str(p): digest(p) for p in paths}
    Path("results/graph144-natural.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
