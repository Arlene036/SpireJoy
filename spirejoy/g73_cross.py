"""Post-hoc 2x2 swap. Change reward-draft weights only. Never used for training."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay
from g73_eval import file, read
from g73_play import ARMS, BASE, TEST, settings, stamp
from v8_collect import digest

STAGES = ("mean", "full")
FIELDS = ("act1", "act2", "met_boss", "won", "complete_j", "skip_fraction", "cap")


def configure(key, h, s):
    rest, draft = key.split("-")
    cmd, env = settings(rest, h, s)
    ref, e = settings(draft, h, s)
    if (
        digest(Path(env["SPIRE_RELATION"])) != digest(Path(e["SPIRE_RELATION"]))
        or env != {**e, "SPIRE_RELATION": env["SPIRE_RELATION"]}
        or cmd[-2] != "--draft"
        or cmd[-1] != cmd[1]
        or ref[-1] != ref[1]
        or cmd[3:-1] != ref[3:-1]
    ):
        raise ValueError("incompatible snapshots")
    cmd[-1] = ref[-1]
    return cmd, env


def slim(r):
    return {k: r[k] for k in (*FIELDS, "trace54", "hero", "opening")}


def one(job):
    r = slim(replay(job, configure, ARMS))
    if r["cap"] and r != slim(replay(job, configure, ARMS)):
        raise ValueError("unverified cap")
    return r


def estimate(a, b, c, d):
    """Inputs ordered by rest then draft. Positive means Full minus Mean."""
    if not a or any(
        [(r["hero"], r["opening"]) for r in group]
        != [(r["hero"], r["opening"]) for r in a]
        for group in (b, c, d)
    ):
        raise ValueError("unpaired recordings")

    def effect(left, right):
        return {
            f: paired(
                [float(x[f]) - float(y[f]) for x, y in zip(left, right, strict=True)]
            )
            for f in FIELDS
        }

    result = {
        "draft_on_mean": effect(b, a),
        "draft_on_full": effect(d, c),
        "rest_on_mean": effect(c, a),
        "rest_on_full": effect(d, b),
    }
    for name, w in (
        ("draft", (-0.5, 0.5, -0.5, 0.5)),
        ("rest", (-0.5, -0.5, 0.5, 0.5)),
        ("interaction", (1, -1, -1, 1)),
    ):
        result[name] = {
            f: paired(
                [
                    sum(v * float(r[f]) for v, r in zip(w, row, strict=True))
                    for row in zip(a, b, c, d, strict=True)
                ]
            )
            for f in FIELDS
        }
    return result


def main(workers):
    ids = {"actors": {k: stamp(k) for k in STAGES}, "code": digest(Path(__file__))}
    path = BASE / "cross.jsonl"
    tasks = [
        (a + "-" + b, h, s)
        for s in TEST
        for h in HEROES
        for a, b in product(STAGES, repeat=2)
        if a != b
    ]
    if not path.exists():
        tmp = path.with_suffix(".partial")
        with ProcessPoolExecutor(workers) as pool, tmp.open("x") as f:
            print(encode(ids), file=f)
            for j, r in enumerate(pool.map(one, tasks), 1):
                print(encode(r), file=f, flush=True)
                if j % 500 == 0:
                    print(j, flush=True)
        tmp.replace(path)
    cells = {}
    for k in STAGES:
        records = read(k)
        cells[k + "-" + k] = {h: list(map(slim, records[h])) for h in HEROES}
        for h in HEROES:
            if one((k + "-" + k, h, TEST[0])) != cells[k + "-" + k][h][0]:
                raise ValueError("unmodified replay differs")
    with path.open() as f:
        if json.loads(next(f)) != ids:
            raise ValueError("provenance drift")
        for (key, h, s), line in zip(tasks, f, strict=True):
            r = json.loads(line)
            if (h, s) != (r["hero"], r["opening"]):
                raise ValueError("unpaired recordings")
            cells.setdefault(key, {}).setdefault(h, []).append(r)
    out = {
        **ids,
        "files": {k: digest(file(k)) for k in STAGES},
        "cross": digest(path),
        "heroes": {},
    }
    for h in HEROES:
        out["heroes"][h] = {
            "summary": {
                k: {f: fmean(r[f] for r in z[h]) for f in FIELDS}
                for k, z in cells.items()
            },
            "effects": estimate(
                *(cells[a + "-" + b][h] for a, b in product(STAGES, repeat=2))
            ),
        }
    Path("results/graph73-cross.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
