"""Post-hoc factorial replay of pretraining vs joint policies by decision family."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay
from g71_eval import file, read
from g71_play import ARMS, BASE, TEST, settings, stamp
from v8_collect import digest

FAMILIES = ("draft", "other_build", "combat")
METRICS = ("act1", "act2", "won", "complete_j", "skip_fraction", "met_boss", "floor")
KEYS = tuple(map("".join, product("01", repeat=3)))
PARENTS = {"000": "base", "111": "full"}


def mixed(bits, hero, opening):
    if bits not in KEYS:
        raise ValueError("invalid mix")
    args, env = settings("base", hero, opening)
    other, other_env = settings("full", hero, opening)
    if args[-2] != "--draft" or args[-1] != args[1] or other[-1] != other[1]:
        raise ValueError("unexpected CLI")
    if digest(Path(env["SPIRE_RELATION"])) != digest(Path(other_env["SPIRE_RELATION"])):
        raise ValueError("unequal graph")
    if {**env, "SPIRE_RELATION": other_env["SPIRE_RELATION"]} != other_env:
        raise ValueError("unequal samplers")
    cmd = list(args)
    for flag, slot in zip(bits, [-1, 1, 2], strict=True):
        if flag == "1":
            cmd[slot] = other[slot]
    return cmd, env


def project(row):
    return [row["trace54"], *[row[m] for m in METRICS]]


def one(job):
    bits, hero, opening = job
    actors = {bits: ARMS["full"]}
    row = replay(job, mixed, actors)
    if row["cap"] and row != replay(job, mixed, actors):
        raise ValueError("unstable capped run")
    return [bits, hero, opening, project(row)]


def contrasts(cells):
    scores = {}
    for i, name in enumerate(FAMILIES):
        pairs = [(k, k[:i] + "1" + k[i + 1 :]) for k in KEYS if k[i] == "0"]
        scores[name] = {}
        for j, m in enumerate(METRICS, 1):
            scores[name][m] = paired(
                [
                    sum(cells[b][s][j] - cells[a][s][j] for a, b in pairs) / 4
                    for s in TEST
                ]
            )
    return scores


def main(n):
    path = BASE / "swap.jsonl"
    code = digest(Path(__file__))
    src = {k: stamp(k) for k in PARENTS.values()}
    data = {h: {k: {} for k in KEYS} for h in HEROES}
    jobs = [(k, h, s) for s in TEST for k in KEYS if k not in PARENTS for h in HEROES]
    header = encode({"code": code, "source": src})
    done = 0
    if path.exists():
        with path.open() as f:
            if next(f).strip() != header:
                raise ValueError("stale cache")
            for row in f:
                k, h, s, x = json.loads(row)
                if (k, h, s) != jobs[done]:
                    raise ValueError("mismatched cache")
                data[h][k][s] = x
                done += 1
    with ProcessPoolExecutor(n) as pool, path.open("a") as out:
        if not out.tell():
            print(header, file=out, flush=True)
        for idx, r in enumerate(pool.map(one, jobs[done:]), done + 1):
            k, h, s, x = r
            data[h][k][s] = x
            print(encode(r), file=out, flush=True)
            if idx % 1200 == 0:
                print(idx, flush=True)
    report = {
        "actors": src,
        "code": code,
        "history": digest(path),
        "files": {},
        "heroes": {},
    }
    for key, actor in PARENTS.items():
        rows = read(actor)
        report["files"][actor] = digest(file(actor))
        for h in HEROES:
            data[h][key] = {r["opening"]: project(r) for r in rows[h]}
            for s in (TEST[0], TEST[-1]):
                if one((key, h, s))[3] != data[h][key][s]:
                    raise ValueError("parent replay differs")
    for h, cells in data.items():
        report["heroes"][h] = {
            "n": len(TEST),
            "sums": {
                k: {m: sum(x[j] for x in d.values()) for j, m in enumerate(METRICS, 1)}
                for k, d in cells.items()
            },
            "paired": contrasts(cells),
        }
    Path("results/graph71-swap.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
