"""Independent 2,000 opening pairs per hero. No practice or policy search."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g39_play import BIN
from g40_eval import POLICIES as REGISTRY
from g40_eval import replay
from g40_restart import NEW
from v8_collect import digest

OUT = Path("runs/g41")
OPENINGS = [
    s + i for s in (131303000, 131901000, 131503000, 131701000) for i in range(500)
]
POLICIES = {
    "victory41": NEW["random40"],
    "joy41": NEW["joy40"],
    "strict41": NEW["two40"],
    "shared41": OUT / "shared/step64",
    "fade41": OUT / "fade/step128",
    "hold41": OUT / "hold/step128",
}
OLD = {"victory41": "random40", "joy41": "joy40", "strict41": "two40"}


def lock(key):
    path = POLICIES[key]
    src = (
        Path("results/graph40-restart.json")
        if key in OLD
        else path.parent / "complete.json"
    )
    ref = json.loads(src.read_text())
    if key in OLD:
        ref = ref["locks"][OLD[key]]
    actual = identity(path)
    if ref["model"] != actual:
        raise ValueError("policy changed")
    return {
        "model": actual,
        "runner": digest(BIN),
        "code": {
            name: digest(Path(name))
            for name in (
                "g41_eval.py",
                "g40_eval.py",
                "g39_play.py",
                "joyrm/settled30.py",
                "joyrm/finish39.py",
                "g34_eval.py",
                "g35_eval.py",
                "g36_events.py",
                "v9_score.py",
            )
        },
    }


def jobs(key):
    return [(key, h, s) for s in OPENINGS for h in HEROES]


def file(key):
    return OUT / (key + ".jsonl")


def read(key):
    with file(key).open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    if header != lock(key) or [(key, r["hero"], r["opening"]) for r in rows] != jobs(
        key
    ):
        raise ValueError("unmatched evaluation")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def play(key, n):
    if key in REGISTRY:
        raise ValueError("policy conflict")
    if file(key).exists():
        read(key)
        return
    REGISTRY[key] = POLICIES[key]
    temp = file(key).with_suffix(".partial")
    header = lock(key)
    try:
        with ThreadPoolExecutor(n) as pool, temp.open("w") as f:
            print(encode(header), file=f)
            for i, v in enumerate(pool.map(replay, jobs(key)), 1):
                if v["cap"] and encode(
                    replay((key, v["hero"], v["opening"]))
                ) != encode(v):
                    raise ValueError("unverified prefix")
                print(encode(v), file=f)
                if i % 1000 == 0:
                    print(key, i, flush=True)
        if header != lock(key):
            raise ValueError("changed evaluation")
        temp.replace(file(key))
    finally:
        del REGISTRY[key]


if __name__ == "__main__":
    for key in sys.argv[2:]:
        play(key, int(sys.argv[1]))
