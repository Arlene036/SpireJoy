"""A single graph intervention per fresh opening, followed by the same policy."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g57_context import soft
from g65_panel import paired
from g92_match import project
from g111_rescue import mixed as evaluate
from g116_play import BASE, TEST, settings, stamp
from v8_collect import digest

START = 281100000
SIZE = 96
REPS = 2
ROOT = BASE / "decisions"
RESULT = Path("results/graph116-decisions.json")
METRICS = ("W", "J", "focus", "return", "next3")
LEVELS = ("off", "full", "boost")


def choose(g):
    for pick, ctx in zip(g["picks"], g["kg"], strict=True):
        act, floor, offers, idx, j = pick
        start, _, _, z, x, actual = ctx
        if j != start or len(z) != len(offers):
            raise ValueError("unpaired picks")
        take = np.array([k == 17 for k, _ in offers])
        if (
            take.sum() < 2
            or sum(k == 18 for k, _ in offers) != 1
            or take.sum() != len(offers) - 1
        ):
            continue
        p = np.stack([project(z, x, take, a) for a in (0, 1, 4)])
        if (
            np.max(np.abs(p[1] - soft(np.asarray(actual)))) > 3e-6
            or np.ptp(p[:, ~take]) > 1e-7
        ):
            raise ValueError("misaligned draft probabilities")
        tv = float(np.abs(p[1] - p[0]).sum() / 2)
        if tv >= 0.10:
            return act, floor, idx, j, p, tv, int(np.flatnonzero(~take)[0])
    return None


def metrics(g, start):
    r = evaluate(g, full=True)
    w, j, k = int(g["won"]), r["average"], r["joy"]
    fights = g["bosses"]
    c = sum(
        fights[str(i)]["cleared"] for i in range(start, min(start + 3, len(fights)))
    )
    return [w, j, k, (w + k) / 2, int(w or c == 3)]


def fork(h, s):
    c, e = settings("full", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"]:
        raise ValueError("unmatched opening")
    a = choose(g)
    if a is None:
        return {"status": "unexposed"}
    act, floor, idx, j, p, tv, stop = a
    n = p.shape[1]
    with TemporaryDirectory() as tmp:
        c[5:7] = ["sweep", Path(tmp) / "fork", str(j)]
        e.update(SPIRE_FORK53="10", SPIRE_REPS53=str(REPS + 1))
        ref, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    start = offset(g, j, False)
    if (
        ref["trace54"] != g["trace54"]
        or any(
            ref[k] != g[k] or arms[idx][k] != g[k]
            for k in ("won", "deck", "floor", "bosses")
        )
        or [r["fork"] for r in arms]
        != [[j, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
        or any(r["practice"] or r["retry"] or r["restart62"] for r in arms)
        or any(
            r["bosses"][str(i)] != g["bosses"][str(i)]
            for i in range(start)
            for r in arms
        )
    ):
        raise ValueError("invalid continuation")
    if any("cap" in r for r in arms):
        return {"status": "cap"}
    # Stream zero selects the menu and checks the factual replay. Exclude it.
    v = np.array([metrics(r, start) for r in arms[n:]]).reshape(REPS, n, len(METRICS))
    return {
        "status": "ok",
        "act": act,
        "floor": floor,
        "p": p.tolist(),
        "outcomes": v.tolist(),
        "stop": stop,
        "tv": tv,
    }


def collect(job):
    h, s, meta = job
    out = ROOT / f"{h}-{s}.json"
    if not out.exists():
        record = fork(h, s)
        out.with_suffix(".partial").write_text(encode([meta, h, s, record]))
        out.with_suffix(".partial").replace(out)
    bind, a, b, row = json.loads(out.read_text())
    if (bind, a, b) != (meta, h, s):
        raise ValueError("stale forks")
    return row


def describe(rows):
    observed = [r for r in rows if r["status"] == "ok"]
    if not observed:
        raise ValueError("no draft interventions")
    y = np.stack([np.array(r["p"]) @ np.mean(r["outcomes"], axis=0) for r in observed])
    return {
        "n": len(rows),
        "eligible": len(observed),
        "capped": sum(x["status"] == "cap" for x in rows),
        "forks": sum(len(r["p"][0]) * REPS for r in observed),
        "tv": float(np.mean([r["tv"] for r in observed])),
        "changed": sum(
            int(np.argmax(r["p"][0]) != np.argmax(r["p"][1])) for r in observed
        ),
        "means": {
            k: dict(zip(METRICS, y[:, i].mean(0).tolist(), strict=True))
            for i, k in enumerate(LEVELS)
        },
        "contrasts": {
            LEVELS[b] + "-" + LEVELS[a]: {
                k: paired(y[:, b, i] - y[:, a, i]) for i, k in enumerate(METRICS)
            }
            for a, b in [(0, 1), (1, 2)]
        },
    }


def report(workers=None):
    meta = {
        "actor": stamp("full"),
        "version": digest(Path(__file__)),
        "start": START,
        "size": SIZE,
        "reps": REPS,
    }
    seeds = range(START, START + SIZE)
    if set(TEST).intersection(seeds):
        raise ValueError("shared openings")
    jobs = [(h, s, meta) for s in seeds for h in HEROES]
    if workers:
        ROOT.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(collect, jobs))
    files = [ROOT / f"{h}-{s}.json" for h, s, _ in jobs]
    return {
        "meta": meta,
        "records": [digest(f) for f in files],
        **{h: describe([collect((h, s, meta)) for s in seeds]) for h in HEROES},
    }


if __name__ == "__main__":
    result = report(int(sys.argv[1]))
    RESULT.write_text(encode(result) + "\n")
    for h in HEROES:
        print(h, result[h])
