"""Matched policy evaluation. No inference-time search or hand-picked seeds."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_audit import top_changes
from g26_eval import HEROES, STREAM, encode, identity
from g28_build import BIN
from g28_rollout import OUT, PRE, collect
from joyrm.scratch26 import ScratchJoy
from joyrm.scratch27 import evaluate
from v8_collect import digest

TEST = [*range(118303000, 118303500), *range(118901000, 118901500)]
SUBSET = TEST[:64] + TEST[500:564]
POLICIES = {
    "win": OUT / "win/step64",
    "strict": OUT / "strict/step64",
    "practice": OUT / "practice/step64",
    "mid": OUT / "practice/step48",
    "pre": PRE,
}


def keys(key):
    return (POLICIES[key.removesuffix("-off")], not key.endswith("-off"))


def lock(key):
    p, on = keys(key)
    return {
        "model": identity(p),
        "enabled": on,
        "stream": STREAM,
        "source": {
            str(f): digest(Path(f))
            for f in (
                BIN,
                "g28_eval.py",
                "g28_rollout.py",
                "joyrm/scratch27.py",
                "joyrm/scratch26.py",
                "v9_score.py",
                "pulse_reward.py",
            )
        },
    }


def replay(job):
    key, h, s = job
    policy, on = keys(key)
    record, g = collect(policy, h, s, STREAM, graph=on)
    old = ScratchJoy().evaluate(g["bosses"].values())
    if record["joy"] > old["joy"] + 1e-9:
        raise ValueError("new reuse filter increased score")
    high = 0
    if record["won"]:
        from pulse_reward import Pulse

        final = {
            k: b
            for k, b in g["bosses"].items()
            if b["act"] == 3 and b["room"] == "boss"
        }
        if len(final) != 2:
            raise ValueError("incomplete final boss logs")
        pulse = Pulse(h)
        high = int(
            pulse.target({"won": True, "bosses": final}) >= pulse.reference["cut"]
        )
    counts = top_changes(g)
    swaps = sum(counts[k] for k in ("between_cards", "to_skip", "from_skip"))
    usage = Counter()
    hit = absorbed = turns = 0
    for menu, edge in zip(g["picks"], g["kg"], strict=True):
        counts["supported_pick"] += int(edge[2][menu[3]] > 0)
        counts["supported_menu"] += int(max(edge[2]) > 0)
    first_battle = min(g["bosses"], key=int, default=None)
    early = evaluate(
        {
            "won": False,
            "bosses": {first_battle: g["bosses"][first_battle]}
            if first_battle is not None
            else {},
        }
    )
    for b in g["bosses"].values():
        seen = set()
        turns += len({event[1][0] for event in b["events"] if event[1][0] > 0})
        for _, (t, _, _, event) in b["events"]:
            if t > 0 and event[0] == "hit" and event[4]:
                hit += max(0, event[2] - max(event[3], 0))
            if t > 0 and event[0] == "incoming":
                absorbed += max(0, event[1])
            if event[0] == "draw":
                seen.add(event[1])
            if event[0] == "play":
                usage[event[2]] += 1
        counts["unique_seen"] += len(seen)
        counts["unique_played"] += len(
            {a[1] for _, (_, _, _, a) in b["events"] if a[0] == "play"} & seen
        )
    return dict(
        **record,
        hit=hit,
        absorbed=absorbed,
        turns=turns,
        entered=early["fights"],
        first_clear=early["cleared"],
        first_joy=early["joy"],
        hit_turn=hit / max(1, turns),
        block_turn=absorbed / max(1, turns),
        old=old["joy"],
        prior_reuse=old["axes"]["reuse"],
        high=high,
        swaps=swaps,
        size=len(g["deck"]),
        picks=g["picks"],
        graph=counts,
        played=list(usage),
        act1=int(record["acts"] >= 1),
        act2=int(record["acts"] >= 2),
    )


def jobs(key):
    return [(key, h, s) for s in (TEST if keys(key)[1] else SUBSET) for h in HEROES]


def run(key, workers):
    header = lock(key)
    path = OUT / f"test-{key}.jsonl"
    if path.exists():
        read(key)
        print(key, "verified prior test", flush=True)
        return
    temp = path.with_suffix(".tmp")
    with ThreadPoolExecutor(workers) as pool, temp.open("x") as f:
        print(encode(header), file=f)
        for i, r in enumerate(pool.map(replay, jobs(key)), 1):
            print(encode(r), file=f)
            if i % 500 == 0:
                print(key, i, flush=True)
    if header != lock(key):
        raise ValueError("changed during evaluation")
    temp.replace(path)
    print(key, "done", flush=True)


def read(key):
    with (OUT / f"test-{key}.jsonl").open() as f:
        meta = json.loads(next(f))
        rows = list(map(json.loads, f))
    if meta != lock(key) or [(key, r["hero"], r["opening"]) for r in rows] != jobs(key):
        raise ValueError("stale or partial evaluation")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def contrast(a, b, metrics):
    if [x["opening"] for x in a] != [y["opening"] for y in b]:
        raise ValueError("mismatched starts")
    delta = np.array(
        [[x[k] - y[k] for k in metrics] for x, y in zip(a, b, strict=True)]
    )
    n = len(delta) // 2
    rng = np.random.default_rng(27701)
    draws = []
    for _ in range(50):
        ix = rng.integers(n, size=(100, 2, n)) + np.array([0, n])[None, :, None]
        draws.append(delta[ix].mean((1, 2)))
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return dict(
        zip(metrics, np.vstack([delta.mean(0), bounds]).T.tolist(), strict=True)
    )


if __name__ == "__main__":
    for label in sys.argv[2:]:
        run(label, int(sys.argv[1]))
