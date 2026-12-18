"""Exploratory eightfold training after inspecting the fixed panel. No changes to the locked main trial."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import g14_fit
from g14_collect import OUT, ROLES, ROOT, TEST, digest, weights, write
from g14_run import ARMS, config, lock, play, protocol

DOSES = {"large": (True, 8.0), "largeW": (False, 8.0)}
EXTRA = {**{k: k + "14" for k in DOSES}, "loff": "large14", "eight": "split14"}
PLAN = OUT / "dose.json"


def manifest():
    p = OUT / "protocol.json"
    if json.loads(p.read_text()) != protocol():
        raise ValueError("changed main panel")
    return {
        "base": digest(p),
        "source": digest(Path(__file__)),
        "extra": EXTRA,
        "k": 8,
        "after": digest(Path("results/graph14-probe.json")),
    }


@contextmanager
def registered():
    if EXTRA.keys() & ARMS.keys() or DOSES.keys() & g14_fit.CONFIG.keys():
        raise ValueError("conflicting arm")
    ARMS.update(EXTRA)
    g14_fit.CONFIG.update(DOSES)
    try:
        yield
    finally:
        for k in EXTRA:
            del ARMS[k]
        for k in DOSES:
            del g14_fit.CONFIG[k]


def check_training():
    if json.loads(PLAN.read_text()) != manifest():
        raise ValueError("different trial")
    result = {}
    for key, (joy, k) in DOSES.items():
        root = ROOT / EXTRA[key]
        ref = json.loads(
            (ROOT / ARMS["strong" if joy else "strongW"] / "summary.json").read_text()
        )
        row = json.loads((root / "summary.json").read_text())
        if (
            any(
                ref[f] != row[f]
                for f in (
                    "sampling",
                    "start",
                    "data",
                    "payment",
                    "sources",
                    "coverage",
                    "coefficient",
                    "mass",
                )
            )
            or row["sources"] != g14_fit.sources()
            or row["key"] != key
            or row["weights"] != digest(root / "joint.pt")
            or row["conditional"] != k
            or row["actors"] != list(map(digest, weights(EXTRA[key])))
            or row["history"][0]["max_log_error"] > 0.003
            or len(row["history"]) != len(ref["history"])
            or any(s["usage"]["max_skip_error"] > 2e-5 for s in row["history"])
        ):
            raise ValueError("mismatched follow-up")
        result[key] = row
    return result


def panel(key):
    if key not in EXTRA:
        raise ValueError(key)
    if key in DOSES:
        return lock(key), config(key), TEST
    r = config("large" if key == "loff" else "split")
    if key == "loff":
        r["gain"] = r["scale"] = 0.0
    else:
        r["conditional"] = 8.0
    d = OUT / key
    d.mkdir(exist_ok=True)
    write(d / "relation.json", r)
    write(
        d / "lock.json",
        {
            "actors": list(map(digest, weights(EXTRA[key]))),
            "head": digest(d / "relation.json"),
            "plan": digest(PLAN),
        },
    )
    return d, r, TEST


def simulate(jobs, keys):
    if set(keys) != {"eight"}:
        check_training()
    with registered():
        for k in keys:
            panel(k)
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(play, [(k, h, s) for s in TEST for k in keys for h in ROLES]))
        for k in keys:
            panel(k)


if __name__ == "__main__":
    write(PLAN, manifest())
    if sys.argv[1] == "train":
        with registered():
            g14_fit.main(sys.argv[2:] or DOSES)
    elif sys.argv[1] == "run":
        simulate(int(sys.argv[2]), sys.argv[3:] or EXTRA)
    else:
        raise SystemExit("train | run JOBS")
