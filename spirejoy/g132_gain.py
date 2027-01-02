"""Follow-up only. Vary the strength of executed combat search from matched Act 2 entries."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import g132_entry as panel
from g26_eval import HEROES, encode
from g65_panel import paired
from v8_collect import digest

ROOT = panel.play.BASE / "gain"
ACTORS = ("mixed", "aligned")
GAINS = (250000, 500000)
settings = panel.play.settings


def with_gain(k, h, s, audit, gain):
    c, e = settings(k, h, s, audit)
    cfg = e["SPIRE_BLIND51"]
    if len(cfg.split(",")) != 8 or gain not in (*GAINS, 1000000):
        raise ValueError("unknown strength")
    return c, e | {"SPIRE_BLIND51": f"{cfg},{gain},{gain}"}


def one(t):
    h, s = t["hero"], t["opening"]
    p = ROOT / f"{h}-{s}.json"
    if not p.exists():
        rows = {}
        with patch.object(panel.prior, "play", panel.play):
            for gain in (*GAINS, 1000000):
                if gain == 1000000 and s % 16 != 0:
                    continue
                with patch.object(
                    panel.play,
                    "settings",
                    lambda k, h, s, audit, g=gain: with_gain(k, h, s, audit, g),
                ):
                    for actor in ACTORS:
                        rows[f"{actor}_{gain}"] = [
                            panel.prior.run(actor, h, s, t, i)
                            for i in range(panel.REPS)
                        ]
        p.with_suffix(".tmp").write_text(encode(rows))
        p.with_suffix(".tmp").replace(p)
    return json.loads(p.read_text()), digest(p)


def main(n):
    source = panel.origin()
    source["files"]["g132_gain.py"] = digest(Path(__file__))
    panel.prior.src.guard(ROOT, source)
    items = json.loads(panel.INDEX.read_text())["items"]
    with ProcessPoolExecutor(n) as pool:
        trials = list(pool.map(one, items))
    start = Path("results/graph132-entry.json")
    entry = json.loads(start.read_text())
    if entry["source"] != panel.origin():
        raise ValueError("stale control")
    cohorts = defaultdict(list)
    checks = 0
    for job, (row, _), sha in zip(items, trials, entry["hashes"], strict=True):
        h, s = job["hero"], job["opening"]
        p = panel.ROOT / f"{h}-{s}.json"
        if digest(p) != sha:
            raise ValueError("changed controls")
        control = json.loads(p.read_text())["items"]
        for k in ACTORS:
            if s % 16 == 0:
                if row.pop(f"{k}_1000000") != control[k]:
                    raise ValueError("unit strength drift")
                checks += panel.REPS
            row[k] = control[k]
        cohorts[h].append(row)
    if not checks:
        raise ValueError("missing replications")
    out = {
        "source": source,
        "entry_digest": digest(start),
        "replayed": checks,
        "hashes": [code for _, code in trials],
    }
    for h in HEROES:
        out[h] = {}
        for k in ACTORS:
            results = {}
            for m in ("first", "three", "clears", "joy", "pass", "win", "cap"):
                keys = [k, *(f"{k}_{a}" for a in GAINS)]
                means = {
                    key: [fmean(z[m] for z in r[key]) for r in cohorts[h]]
                    for key in keys
                }
                results[m] = {
                    "means": {a: fmean(v) for a, v in means.items()},
                    "diff": {
                        a: paired(
                            [u - v for u, v in zip(means[a], means[k], strict=True)]
                        )
                        for a in keys[1:]
                    },
                }
            print(h, k, results["clears"], flush=True)
            out[h][k] = results
    Path("results/graph132-gain.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
