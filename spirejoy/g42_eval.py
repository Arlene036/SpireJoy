"""Independent 1,000 opening pairs per hero. No practice or policy search."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g39_play import BIN
from g40_eval import POLICIES as REGISTRY
from g40_eval import replay
from g40_restart import NEW
from g42_bank import OUT, PRE
from g42_config import TEST as OPENINGS
from g42_export import FROZEN, raw
from v8_collect import digest

POLICIES = {
    "random42": NEW["random40"],
    "joy42": NEW["joy40"],
    "strict42": NEW["two40"],
    "parent42": PRE,
    "win42": raw("win"),
    "base42": raw("base"),
    "joint42": raw("joint"),
    "combat42": FROZEN,
}
OLD = {"random42": "random40", "joy42": "joy40", "strict42": "two40"}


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
                "g42_eval.py",
                "g42_export.py",
                "g42_config.py",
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
    if key == "win42" and lock(key) == lock("parent42") and file("parent42").exists():
        # Identical actor, simulator, scorer and stream. Verify a subset again.
        baseline = read("parent42")
        REGISTRY[key] = POLICIES[key]
        try:
            for h, rows in baseline.items():
                for row in rows[::100]:
                    if encode(replay((key, h, row["opening"]))) != encode(row):
                        raise ValueError("duplicate policy replay mismatch")
        finally:
            del REGISTRY[key]
        file(key).write_bytes(file("parent42").read_bytes())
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
                if i % 500 == 0:
                    print(key, i, flush=True)
        if header != lock(key):
            raise ValueError("changed evaluation")
        temp.replace(file(key))
    finally:
        del REGISTRY[key]


if __name__ == "__main__":
    for key in sys.argv[2:]:
        play(key, int(sys.argv[1]))
