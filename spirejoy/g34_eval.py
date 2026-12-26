"""Held-out policy tests and crossed exports, without action search."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import HEROES, STREAM, encode, identity
from g29_usage import extract
from g30_eval import performance, review
from g30_rollout import collect
from g31_metrics import audit
from g32_eval import lock as reference
from g32_evidence import audit as sequence
from g33_eval import METRICS as PRIOR
from g33_eval import diagnostics
from g34_design import ARMS, OUT, PRE, STEPS, TEST
from g34_window import audit as window
from v8_collect import digest

POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES["pre"] = PRE
METRICS = (*PRIOR, "past8", "late_peak", "matters", "late_boss_win")


def lock(key):
    from pathlib import Path

    actual = identity(POLICIES[key])
    if actual != json.loads((POLICIES[key].parent / "complete.json").read_text()):
        raise ValueError("checkpoint changed")
    base = reference("pre")
    base["model"] = actual
    for src in ("g33_eval.py", "g34_design.py", "g34_eval.py", "g34_window.py"):
        base["source"][src] = digest(Path(src))
    return base


def replay(job):
    key, h, s = job
    folder = POLICIES[key]
    r, g = collect(folder, h, s, STREAM)
    return measurements(h, r, g)


def measurements(h, r, g):
    high = 0
    if r["won"]:
        from pulse_reward import Pulse

        final = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(final) != 2:
            raise ValueError("missing final logs")
        pulse = Pulse(h)
        high = int(
            pulse.target({"won": True, "bosses": final}) >= pulse.reference["cut"]
        )
    y = performance(g)
    if y["extended"] + 1e-8 < r["joy"]:
        raise ValueError("score regression")
    swaps = sum(
        max(range(len(edge[3])), key=edge[3].__getitem__)
        != max(range(len(edge[-1])), key=edge[-1].__getitem__)
        for edge in g["kg"]
    )
    seq = sequence(g)
    end = window(g)
    return {
        **diagnostics(g),
        "window": end,
        "past8": int(end.get("past", 0) > 0),
        "late_peak": int(end.get("late_peak", 0) > 0),
        "matters": int(end.get("matters", 0) > 0),
        "late_boss_win": int(end.get("late_won", 0) > 0),
        "seq": seq,
        "has_chain": int(seq["effective"] > 0),
        "repeat_chain": int(seq["repeated"] > 0),
        "won_chain": int(seq["productive_wins"] > 0),
        **r,
        **y,
        "audit": audit(g),
        "review": review(g),
        "high": high,
        "swaps": swaps,
        "size": len(g["deck"]),
        "picks": g["picks"],
        "act1": int(r["acts"] >= 1),
        "act2": int(r["acts"] >= 2),
        "usage": {card: sorted(events) for card, events in extract(g).items()},
    }


def jobs(key):
    return [(key, h, s) for s in TEST for h in HEROES]


def read(key):
    with (OUT / f"test-{key}.jsonl").open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    if header != lock(key) or [(key, r["hero"], r["opening"]) for r in rows] != jobs(
        key
    ):
        raise ValueError("mismatched policy or test starts")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def run(key, workers):
    if key in ARMS and not (OUT / key / "complete.json").exists():
        raise ValueError(key)
    header = lock(key)
    path = OUT / f"test-{key}.jsonl"
    if path.exists():
        read(key)
        return
    temp = path.with_suffix(".tmp")
    with ThreadPoolExecutor(workers) as pool, temp.open("x") as f:
        print(encode(header), file=f)
        for i, row in enumerate(pool.map(replay, jobs(key)), 1):
            print(encode(row), file=f)
            if i % 500 == 0:
                print(key, i, flush=True)
    if lock(key) != header:
        raise ValueError("model changed")
    temp.replace(path)
    print(key, "done", flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        run(key, int(sys.argv[1]))
