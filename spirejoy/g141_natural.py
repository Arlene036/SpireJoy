"""Decision-level interventions at identical natural states. Evaluation only."""

import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import g141_play as play
from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g65_panel import paired
from g111_graph import SOURCE
from g131_events import evidence
from g140_natural import observe, runs, temporal
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest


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
        Path("g141_natural.py"),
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
        for k in play.NORMAL:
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
    Path("results/graph141-natural.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
