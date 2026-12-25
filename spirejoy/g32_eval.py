"""Blind openings and separate diagnostic receipts. No inference-time action search."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

from g26_eval import HEROES, STREAM, encode, identity
from g29_usage import extract
from g30_build import BIN
from g30_eval import performance, review
from g30_rollout import collect
from g31_metrics import audit
from g32_evidence import audit as sequence
from g32_probe import OUT, PRE
from g32_rollout import ARMS, STEPS
from v8_collect import digest

TEST = [*range(122303000, 122303500), *range(122901000, 122901500)]
SUBSET = TEST[:64] + TEST[500:564]
POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES["pre"] = PRE
CROSS = {
    "bridge-off": "bridge",
    "strong-off": "strong",
    "bridge-high": "bridge",
    "strong-base": "strong",
}
POLICIES.update({k: OUT / "cross" / k for k in CROSS})


def prepare(key):
    if key not in CROSS:
        return
    dest = POLICIES[key]
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("build.e2ew", "combat.e2ew", "edges.json"):
        src = POLICIES[CROSS[key]] / name
        if name == "edges.json":
            src = (
                POLICIES["strong"] / "edges.json"
                if key == "bridge-high"
                else PRE / ("off.json" if key.endswith("-off") else "edges.json")
            )
        path = dest / name
        if not path.exists():
            copyfile(src, path)
        if digest(src) != digest(path):
            raise ValueError("mismatched cross")


METRICS = (
    "won",
    "has_chain",
    "repeat_chain",
    "won_chain",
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
    folder = POLICIES[key]
    files = (
        BIN,
        "g30_eval.py",
        "g32_eval.py",
        "g32_evidence.py",
        "g31_metrics.py",
        "g14_cycle.py",
        "joyrm/realized.py",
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


def replay(job):
    key, h, s = job
    folder = POLICIES[key]
    r, g = collect(folder, h, s, STREAM)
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
    return {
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
    return [(key, h, s) for s in (SUBSET if key in CROSS else TEST) for h in HEROES]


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
    prepare(key)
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
