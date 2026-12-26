"""Held-out policy tests and crossed exports, without action search."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile

from g26_eval import HEROES, STREAM, encode, identity
from g29_usage import extract
from g30_eval import performance, review
from g30_rollout import collect
from g31_metrics import audit
from g32_eval import METRICS as COMMON
from g32_eval import lock as reference
from g32_evidence import audit as sequence
from g33_design import ARMS, OUT, PRE, STEPS, SUBSET, TEST
from v8_collect import digest

# Each export includes its own learned input block.
CROSS = {
    f"{a}-{b}": (a, b)
    for a, b in (("rank", "ppo"), ("ppo", "rank"), ("dual", "rank"), ("rank", "dual"))
}
POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES.update({k: OUT / "cross" / k for k in CROSS})
POLICIES["pre"] = PRE
METRICS = (
    *COMMON,
    "triple",
    "hard_triple",
    "triple_win",
    "new_cards",
    "skip_fraction",
    "reached2boss",
)


def verify(k):
    path = POLICIES[k]
    stamp = identity(path)
    if k in ARMS:
        expected = json.loads((OUT / k / "complete.json").read_text())
    elif k == "pre":
        expected = json.loads((PRE.parent / "complete.json").read_text())
    else:
        a, b = CROSS[k]
        x, y = verify(a), verify(b)
        expected = dict(x, combat=y["combat"])
    if stamp != expected:
        raise ValueError("checkpoint or tower mismatch")
    return stamp


def prepare(k):
    if k in CROSS:
        a, b = CROSS[k]
        dest = POLICIES[k]
        dest.mkdir(exist_ok=True, parents=True)
        for f in ("combat.e2ew", "build.e2ew", "edges.json"):
            src = POLICIES[b if f == "combat.e2ew" else a] / f
            if not (dest / f).exists():
                copyfile(src, dest / f)
    verify(k)


def lock(k):
    base = reference("pre")
    base["model"] = verify(k)
    from pathlib import Path

    for name in ("g33_design.py", "g33_eval.py"):
        base["source"][name] = digest(Path(name))
    return base


def hits(b):
    """Count plays with at least one observed positive direct enemy HP change."""
    stack = []
    spans = defaultdict(set)
    for j, (t, _, _, e) in b["events"]:
        if t > 8:
            break
        if e[0] == "play":
            stack.append((j, e[3]))
        if e[0] == "finish":
            stack.pop()
        if (
            e[0] == "hit"
            and t
            and stack
            and not stack[-1][1]
            and e[4]
            and e[5][0] == "self"
            and e[2] > max(0, e[3])
        ):
            spans[t].add(stack[-1][0])
    return max(map(len, spans.values()), default=0)


def diagnostics(g):
    fights = [b for _, b in sorted(g["bosses"].items(), key=lambda item: int(item[0]))]
    events = [b for b in fights if hits(b) >= 3]
    options = [m for m in g["picks"] if any(x[0] == 18 for x in m[2])]
    skip = sum(m[2][m[3]][0] == 18 for m in options)
    return {
        "triple": int(bool(events)),
        "hard_triple": int(any(b["room"] in ("elite", "boss") for b in events)),
        "triple_win": int(any(b["cleared"] for b in events)),
        "skip_fraction": skip / max(1, len(options)),
        "new_cards": sum(m[2][m[3]][0] == 17 for m in g["picks"]),
        "reached2boss": int(any(b["room"] == "boss" and b["act"] == 2 for b in fights)),
        "stop": (
            "win"
            if g["won"]
            else (
                "other"
                if not fights or fights[-1]["cleared"]
                else f"{fights[-1]['act']}_{fights[-1]['room']}"
            )
        ),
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
        **diagnostics(g),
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
