"""Paired main effects, conditional contrasts and the difference of differences."""

import json
from statistics import fmean

import numpy as np

import g132_play as play
from g26_eval import HEROES
from g65_panel import paired
from v8_collect import digest


def contrasts(a, b, c, d):
    x = np.asarray([a, b, c, d], dtype=np.float64)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("unpaired or empty")
    a, b, c, d = x
    return {
        "branch": paired(((b - a) + (d - c)) / 2),
        "replay": paired(((c - a) + (d - b)) / 2),
        "interaction": paired(a + d - b - c),
        "combined": paired(d - a),
    }


def evidence(k, h):
    samples = json.loads((play.BASE / f"{k}-battles.json").read_text())["samples"]
    data = [(s, t) for hero, s, t in samples if hero == h]
    if [s for s, _ in data] != play.TEST:
        raise ValueError("different evidence order")
    return [t for _, t in data]


def report(entry):
    if play.CELLS != ("mixed", "branch", "replay", "aligned"):
        raise ValueError("wrong cell order")
    g = {k: play.read(k) for k in (*play.CELLS, *(t + "_net" for t in play.CELLS))}
    origins = json.loads((play.BASE / "entries/origins.json").read_text())["items"]
    cohorts = {h: [] for h in HEROES}
    for r, sha in zip(origins, entry["hashes"], strict=True):
        h, s = r["hero"], r["opening"]
        p = play.BASE / f"entries/{h}-{s}.json"
        if digest(p) != sha:
            raise ValueError("entry changed")
        cohorts[h].append(json.loads(p.read_text())["items"])
    out = {}
    for h in HEROES:
        doc = {}
        for suffix in ("", "_net"):
            keys = [k + suffix for k in play.CELLS]
            for k in keys:
                if [r["opening"] for r in g[k][h]] != play.TEST:
                    raise ValueError("mismatched openings")
            for t in ("act1", "act2", "won", "complete_j", "met_boss"):
                doc[t + suffix] = contrasts(*[[r[t] for r in g[k][h]] for k in keys])
        data = [evidence(k, h) for k in play.CELLS]
        for t in (
            "all_theme_two_wins",
            "second_theme_two_wins",
            "second_energy_two_wins",
            "metrics_any_high",
        ):
            doc[t] = contrasts(*[[v.get(t, 0) for v in rows] for rows in data])
        if len(cohorts[h]) != entry[h]["entries"]:
            raise ValueError("entry count")
        for t in ("first", "three", "clears", "boss", "pass", "joy"):
            doc["entry_" + t] = contrasts(
                *[
                    [fmean(z[t] for z in row[k]) for row in cohorts[h]]
                    for k in play.CELLS
                ]
            )
        out[h] = doc
    return out
