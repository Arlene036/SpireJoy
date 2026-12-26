"""Independent, paired full-game evaluation with no search at test time."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g34_eval import measurements
from g35_eval import METRICS as PRIOR
from g35_eval import timing
from g35_strict import MODELS
from g36_events import EVENTS, audit
from g39_design import ARMS, OUT, PRE, RETEST, STEPS, TEST
from g39_play import BIN, collect
from joyrm.finish39 import adjust
from joyrm.settled30 import evaluate
from v8_collect import digest

POLICIES = {k: OUT / k / f"step{STEPS}" for k in ARMS}
POLICIES.update(
    strict=Path("runs/g38/joint/step160"),
    pre=PRE,
    joy=MODELS["pretrain"],
    root=MODELS["victory"],
)
METRICS = (*PRIOR, *EVENTS, "guarded")


def lock(key):
    actual = identity(POLICIES[key])
    if key in ("joy", "root"):
        expected = json.loads(Path("results/graph35-fresh.json").read_text())["models"][
            "pretrain" if key == "joy" else "victory"
        ]
        if key == "root" and expected != identity(MODELS["random"]):
            raise ValueError("random control changed")
    elif key in ("pre", "strict"):
        expected = json.loads(Path("results/graph38.json").read_text())["locks"][
            "joint" if key == "strict" else "course"
        ]["model"]
    else:
        expected = json.loads((POLICIES[key].parent / "complete.json").read_text())
    if actual != expected:
        raise ValueError("changed actor")
    files = (
        "g39_eval.py",
        "g39_design.py",
        "g36_events.py",
        "g34_eval.py",
        "g35_eval.py",
        "g39_play.py",
        "joyrm/finish39.py",
        "g30_eval.py",
        "v9_score.py",
        "joyrm/settled30.py",
        "joyrm/realized.py",
        "g32_evidence.py",
    )
    return {
        "model": actual,
        "runner": digest(BIN),
        "source": {k: digest(Path(k)) for k in files},
    }


def replay(job):
    key, h, s = job
    r, g = collect(POLICIES[key], h, s, STREAM)
    v = measurements(h, r, g)
    v.update(timing(g))
    v.update(audit(g))
    for kind in ("elite", "boss"):
        v["met_" + kind] = int(
            any(b["act"] == 1 and b["room"] == kind for b in g["bosses"].values())
        )
    v["guarded"] = adjust(g, evaluate(g, full=True))["joy"]
    if v["cap"] and (g["cap"][0] != "turns" or v["won"]):
        raise ValueError("unexpected cap")
    if abs(v["complete_j"] - v["extended"] - v["late_lift"]) > 1e-8:
        raise ValueError("mismatched windows or capped run")
    return v


def jobs(key, confirm):
    return [(key, h, s) for s in (RETEST if confirm else TEST) for h in HEROES]


def file(key, confirm):
    return OUT / (("replicate-" if confirm else "test-") + key + ".jsonl")


def read(key, confirm=False):
    with file(key, confirm).open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    if header != lock(key) or [(key, r["hero"], r["opening"]) for r in rows] != jobs(
        key, confirm
    ):
        raise ValueError("changed input")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def run(key, workers, confirm=False):
    start = lock(key)
    path = file(key, confirm)
    if path.exists():
        read(key, confirm)
        return
    temp = path.with_suffix(".tmp")
    with ThreadPoolExecutor(workers) as pool, temp.open("x") as f:
        print(encode(start), file=f)
        for n, r in enumerate(pool.map(replay, jobs(key, confirm)), 1):
            print(encode(r), file=f)
            if n % 500 == 0:
                print(key, n, flush=True)
    if start != lock(key):
        raise ValueError("changed policy")
    temp.replace(path)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(k, int(sys.argv[1]))
        run(k, int(sys.argv[1]), True)
