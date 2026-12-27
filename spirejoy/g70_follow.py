"""Post-test replication for a deployment failure. Never imported for training.

Replay every legal option at the first opportunity. Keep only the 32 streams
after the four used by the screening analysis. No cherry-picking of targets.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g54_choices
from effect_rules import load_vocab
from g26_eval import encode
from g57_context import GRAPH
from g70_eval import file, read, settings
from v8_collect import digest

NAME = "MASTER_PLANNER"
EXTRA = 32
FIRST = g54_choices.REPS


def follow(job):
    _h, r, _n, ids = job
    a = g54_choices.compare(job, configure=settings, sampled=True)[2]
    with patch.object(g54_choices, "REPS", FIRST + EXTRA):
        b = g54_choices.compare(job, configure=settings, sampled=True)[2]
    if (
        not isinstance(a, dict)
        or a["targets"] != 1
        or any(a[k] != b[k] for k in ("targets", "act", "turn", "actions", "q_delta"))
    ):
        raise ValueError("different first opportunity")
    t = next(i for _, _, o, c, i in r["picks"] if o[c][0] == 17 and o[c][1] in ids)
    deck = next(d for i, d, *_ in r["context57"] if i == t)
    roles = json.loads(GRAPH.read_text())["roles"]
    v = {"opening": r["opening"], "before": deck, "index": t, "summary": a}
    for k in ("discard", "draw"):
        v[k] = [x for x in deck if x.removesuffix("_CARD") in roles[k]]
    for k in ("forced_mean", "played_mean", "others_mean"):
        diff = (np.array(b[k]) * (FIRST + EXTRA) - np.array(a[k]) * FIRST) / EXTRA
        v[k] = diff.tolist()
    for k in (
        "proven_mark",
        "discard_events",
        "autoplay_events",
        "discard_to_auto",
        "later_in_control",
        "recorded",
    ):
        v[k] = b[k] - a[k]
        if not 0 <= v[k] <= EXTRA:
            raise ValueError("inconsistent stream counts")
    if v["recorded"] != EXTRA:
        raise ValueError("unverified intervention")
    return v


def main(workers):
    ref = Path("results/graph70-choices.json")
    first = json.loads(ref.read_text())
    ids = [
        i
        for i, (t, k) in load_vocab().items()
        if t == "card" and k.removesuffix("_CARD") == NAME
    ]
    jobs = [
        ("Silent", r, NAME, ids)
        for r in read("full")["Silent"]
        if "picked" in r["usage"].get(NAME, [])
    ]
    checks = [v for name, h, v in first["rows"] if name == NAME and h == "Silent"]
    eligible = []
    missing = []
    for job, v in zip(jobs, checks, strict=True):
        if isinstance(v, dict):
            eligible.append(job)
        elif v in ("forced", "ambiguous_boundary", "no_window"):
            missing.append({"opening": job[1]["opening"], "reason": v})
        else:
            raise ValueError("unexpected opportunity status")
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(follow, eligible))
    if [r["summary"] for r in data] != [
        v for v in checks if isinstance(v, dict)
    ] or digest(file("full")) != first["source"]:
        raise ValueError("original controls drifted")
    out = {
        "parent": digest(ref),
        "graph": digest(GRAPH),
        "streams": EXTRA,
        "source": digest(Path(__file__)),
        "rows": data,
        "unavailable": missing,
    }
    Path("results/graph70-follow.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
