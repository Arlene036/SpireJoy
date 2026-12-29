"""Evidence of post-pick reuse and delayed damage in sampled trajectories."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import encode
from g29_usage import name, vocab
from g53_screen import execute
from g81_settlement import observe
from g83_eval import file, read
from g83_play import settings, stamp
from v8_collect import digest


def replay(job):
    h, r, keys, actor = job
    g = json.loads(execute(*settings(actor, h, r["opening"], False)).stdout)
    if any(g[k] != r[k] for k in ("won", "floor", "picks")):
        raise ValueError("changed path")
    first = {}
    for menu, start in zip(g["picks"], g["completed"], strict=True):
        kind, c = menu[2][menu[3]]
        if kind == 17:
            first.setdefault(name(vocab()[c][1]), start)
    if not keys <= first.keys():
        raise ValueError("missing pick")
    rows = {k: Counter() for k in keys}
    for j in range(min(first[k] for k in keys), len(g["bosses"])):
        observed = observe(g["bosses"][str(j)])
        for k in keys:
            if first[k] <= j and k in observed:
                rows[k].update(observed[k])
    for k, x in rows.items():
        flags = r["usage"][k]
        for metric, tag in (
            ("played", "play"),
            ("repeat", "repeat"),
            ("direct8", "contributed"),
        ):
            if bool(x[metric]) != (tag in flags):
                raise ValueError("usage discrepancy")
        x.update(
            runs=1,
            used_runs=int(x["played"] > 0),
            repeat_runs=int(x["repeat"] > 0),
            direct_runs=int(x["direct8"] > 0),
            delayed_runs=int(x["ticks"] > 0),
            upstream_runs=int(x["linked_ticks"] > 0),
            recovered_runs=int(x["ticks"] > 0 and not x["direct8"]),
            triggered_runs=int(x["marked"] + x["generated"] > 0),
        )
    return h, rows


def main(n, actor="full"):
    if actor not in ("strict", "full"):
        raise ValueError(actor)
    suffix = "-strict" if actor == "strict" else ""
    panel = Path("results/graph15.json")
    names = json.loads(panel.read_text())["community"]
    jobs = []
    out = {h: {k: Counter() for k in cards} for h, cards in names.items()}
    for h, rs in read(actor).items():
        for r in rs:
            keys = {
                k
                for k, flags in r["usage"].items()
                if k in names[h] and "picked" in flags
            }
            if keys:
                jobs.append((h, r, keys, actor))
    with ProcessPoolExecutor(n) as pool:
        for i, (h, d) in enumerate(pool.map(replay, jobs), 1):
            for k, t in d.items():
                out[h][k].update(t)
            if i % 100 == 0:
                print(i, len(jobs), flush=True)
    result = {
        "code": digest(Path(__file__)),
        "actors": stamp(actor),
        "data": digest(file(actor)),
        "panel": digest(panel),
        "n": len(jobs),
        "heroes": out,
    }
    Path(f"results/graph83{suffix}-settlement.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
