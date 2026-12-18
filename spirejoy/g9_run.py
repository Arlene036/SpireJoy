"""Matched starts and a separate graph-off test for both construction policies."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import g8_run
from g9_collect import OUT, PLAN, ROLES, ROOT, TEST, digest, write

ARMS = {
    "sparse": "ramp8",
    "win": "win9",
    "wide": "wide9",
    "off": "wide9",
    "postwin": "postwin9",
    "balanced": "balanced9",
    "balanced_off": "balanced9",
}
PRIMARY = dict(ARMS)
ARMS.update(double="balanced9", strong="strong9", strong_off="strong9")
KEYS = tuple(ARMS)
COMPARISONS = [
    *PLAN["primary"],
    "balanced-wide",
    "balanced-postwin",
    "balanced-balanced_off",
    "balanced_off-off",
    "postwin-win",
    "balanced-sparse",
]


INITIAL_PAIRS = list(COMPARISONS)
COMPARISONS.extend(
    [
        "strong-balanced",
        "strong-strong_off",
        "strong-double",
        "strong_off-balanced_off",
        "double-balanced",
        "strong-postwin",
    ]
)


def policy(k):
    p = ROOT / ARMS[k]
    if (
        digest(p / "relation.json")
        != json.loads((p / "summary.json").read_text())["relation"]
    ):
        raise ValueError("stale adapter")
    r = json.loads((p / "relation.json").read_text())
    if k == "double":
        r["scale"] *= 2.0
    if k in ("off", "balanced_off", "strong_off"):
        r["scale"] = 0.0
    return r


def validate(k):
    return g8_run.validate(
        k, folder=OUT, panel=TEST, actor=ARMS.__getitem__, config=policy
    )


def run(keys, jobs):
    if json.loads((OUT / "lock.json").read_text())["plan"] != PLAN:
        raise ValueError("plan mismatch")
    write(
        OUT / "protocol.json",
        {
            "arms": PRIMARY,
            "comparisons": INITIAL_PAIRS,
            "panel": TEST,
            "sim": digest(g8_run.BIN),
        },
    )
    write(
        OUT / "dose.json",
        {
            "arms": ARMS,
            "comparisons": COMPARISONS,
            "panel": TEST,
            "sim": digest(g8_run.BIN),
        },
    )
    for key in keys:
        validate(key)
    with ThreadPoolExecutor(jobs) as pool:
        list(
            pool.map(
                partial(g8_run.episode, folder=OUT, actor=ARMS.__getitem__),
                [(k, h, s) for k in keys for s in TEST for h in ROLES],
            )
        )
    for key in keys:
        validate(key)


if __name__ == "__main__":
    run(sys.argv[1:] or KEYS, 3 if sys.argv[1:] == ["sparse"] else 11)
