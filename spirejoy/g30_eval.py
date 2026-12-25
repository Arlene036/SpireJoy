"""Blind openings and separate diagnostic receipts. No inference-time action search."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g29_measures import facts
from g29_usage import extract
from g30_build import BIN
from g30_rollout import ARMS, OUT, PRE, STEPS, collect
from joyrm.settled30 import credit, scalar
from v8_collect import digest

TEST = [*range(120303000, 120303500), *range(120901000, 120901500)]
SUBSET = TEST[:64] + TEST[500:564]
POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES["pre"] = PRE
METRICS = (
    "won",
    "high",
    "act1",
    "act2",
    "floor",
    "cleared",
    "joy",
    "extended",
    "productive",
    "elite_reach",
    "first_elite",
    "boss_reach",
    "first_boss",
    "links3",
    "draws3",
    "combat_length",
    "removals",
    "late",
    "early",
)


def lock(key):
    folder = POLICIES[key.removesuffix("-off")]
    files = (
        BIN,
        "g30_eval.py",
        "g30_rollout.py",
        "joyrm/settled30.py",
        "joyrm/scratch27.py",
        "v9_score.py",
        "g29_measures.py",
        "g29_usage.py",
        "pulse_reward.py",
    )
    return {
        "model": identity(folder),
        "enabled": not key.endswith("-off"),
        "stream": STREAM,
        "source": {str(f): digest(Path(f)) for f in files},
    }


def performance(g):
    battles = [b for _, b in sorted(g["bosses"].items(), key=lambda p: int(p[0]))]
    audit = Counter()
    total = 0.0
    for b in battles:
        new, delta = credit(b)
        total += scalar(new)
        audit.update(delta)
        events = b["events"]
        seen = {a[1] for _, (_, _, _, a) in events if a[0] == "draw"}
        used = {a[1] for _, (_, _, _, a) in events if a[0] == "play"}
        audit.update(seen=len(seen), used=len(seen & used))
    y = facts(g)
    for kind in ("elite", "boss"):
        first = next((b for b in battles if b["room"] == kind), None)
        y["first_" + kind] = int(first is not None and first["cleared"])
    # Partition before training summary. An early trigger is not required for a later payoff.
    y["extended"] = total / max(1, len(battles))
    y["late"] = int(audit["ticks"] > 0)
    y["early"] = int(y["links3"] > 0)
    y["evidence"] = audit
    return y


def review(g):
    """Test only. Track timing directly at extra draws and follow newly marked instances."""
    report = Counter()
    for b in g["bosses"].values():
        seen = set()
        marks = set()
        for i, (t, _, _, e) in b["events"]:
            if e[0] == "power" and e[1] == "CorrosiveWave" and e[3]:
                seen.add(t)
                report["wave_installs"] += 1
            if e[0] == "draw" and not e[3] and seen:
                active = any(
                    k == "CorrosiveWave" and n > 0
                    for _, rows in e[4]
                    for k, _, n in rows
                )
                report["later_draw"] += 1
                report["active_draw"] += int(active)
                if active:
                    report["wave_run"] = 1
            if (
                e[0] == "flash"
                and e[1] == "MasterPlanner"
                and i + 1 < len(b["observed"])
            ):
                new = set(b["observed"][i + 1][1]) - set(b["observed"][i][1])
                marks.update(new)
                report["marks"] += len(new)
            if e[0] == "play" and e[3] and e[1] in marks:
                report["mark_auto"] += 1
                report["marked_run"] = 1
            if e[0] == "power" and e[3] and e[1] == "MasterPlanner":
                report["planner_installs"] += 1
    return report


def replay(job):
    key, h, s = job
    folder = POLICIES[key.removesuffix("-off")]
    r, g = collect(folder, h, s, STREAM, graph=not key.endswith("-off"))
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
    return {
        **r,
        **y,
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
    return [
        (key, h, s) for s in (SUBSET if key.endswith("-off") else TEST) for h in HEROES
    ]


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
