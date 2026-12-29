"""Evidence of post-pick reuse and delayed damage in sampled trajectories."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import encode
from g29_usage import audit, name, vocab
from g53_screen import execute
from g81_eval import file, read
from g81_play import settings, stamp
from joyrm.settled30 import trace, window
from v8_collect import digest


def upstream(events, ticks):
    """Associate, never add, previously confirmed ticks to witnessed self powers.

    Require one install, a flat play frame and the same preceding self flash
    for every positive grant to this target. Mixed providers stay unknown.
    """
    origins = {}
    stack = []
    sources = {}
    for i, (t, _, _, a) in events:
        if a[0] == "play":
            if stack:
                stack[-1]["nested"] = True
            stack.append({"i": i, "nested": False, "uid": a[1]})
        elif a[0] == "finish":
            v = stack.pop()
            if v["uid"] != a[1]:
                raise ValueError("invalid play stack")
            if v["nested"]:
                for key, links in sources.items():
                    if key[0] == v["i"]:
                        links.add(None)
        elif a[0] == "power" and a[2] > 0:
            target = a[4][0]
            if target == "self":
                origins.setdefault(a[1], set()).add(
                    stack[0]["i"] if len(stack) == 1 else None
                )
            elif a[1] == "Poison" and stack:
                cause = None
                if len(stack) == 1 and i and events[i - 1][1][0] == t:
                    prev = events[i - 1][1][3]
                    if prev[0] == "flash" and prev[2] == "self":
                        opts = origins.get(prev[1], set())
                        if len(opts) == 1 and None not in opts:
                            origin = next(iter(opts))
                            if origin < stack[0]["i"]:
                                cause = origin
                sources.setdefault((stack[-1]["i"], target), set()).add(cause)
    for j, trigger, n in ticks:
        if trigger is None:
            continue
        candidates = sources.get((trigger, events[j][1][3][1]), set())
        if len(candidates) == 1 and None not in candidates:
            yield next(iter(candidates)), trigger, j, n


def observe(b):
    seen = audit(b)
    out = {
        k: Counter(
            played=int("play" in r),
            direct8=int("contributed" in r),
            repeat=int("repeat" in r),
        )
        for k, r in seen.items()
    }
    events = b["events"]

    def source(i):
        x = events[i][1][3]
        if x[0] != "play":
            raise ValueError("missing source")
        return out[name(x[2])]

    for i, (_, _, _, e) in events:
        if e[0] == "play":
            source(i).update(plays=1)
    ticks, links = trace(b, limit=window(b, True))
    for _, i, damage in ticks:
        if i is not None:
            source(i).update(ticks=1, damage=damage)
    for origin, _, _, n in upstream(events, ticks):
        source(origin).update(linked_ticks=1, linked_damage=n)
    for i, _, kind in links:
        source(i).update([kind])
    return out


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
    Path(f"results/graph81{suffix}-settlement.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
