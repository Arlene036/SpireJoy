"""Exploratory refit on a mixture chosen after seeing the primary comparisons."""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from g26_eval import encode
from g111_bank import BASE, TEST
from g111_play import settings as primary
from g111_play import stamp as primary_stamp
from joyrm.earned111 import evaluate
from v8_collect import digest

ROOT = BASE / "mixture"
KEY = "blend"
OUT = Path("results/graph111-rescue.json")


def mixed(game, *, full):
    x = evaluate(game, full=full)
    x["joy"] = 0.90 * x["joy"] + 0.10 * x["average"]
    return x


def sources(_):
    from g111_train import sources as source

    return source("full") | {
        f: digest(Path(f)) for f in ("g111_rescue.py", "results/graph111-blend.json")
    }


def train(n):
    import g89_collect
    import g110_train as runner
    from g111_train import schedule

    with (
        patch.multiple(runner, BASE=ROOT, sources=sources, schedule=schedule),
        patch.object(g89_collect, "evaluate", mixed),
    ):
        runner.run("full", n)


def redirect(p):
    q = Path(p)
    frozen = BASE / "full" / "step176"
    return (
        ROOT / "full" / "step176" / q.relative_to(frozen)
        if q.is_relative_to(frozen)
        else q
    )


def settings(k, h, s, audit=True):
    if k != KEY:
        raise ValueError(k)
    c, e = primary("full", h, s, audit)
    c = [
        redirect(p)
        if isinstance(p, (str, Path)) and str(p).startswith(str(BASE / "full"))
        else p
        for p in c
    ]
    if (
        any(str(p).startswith(str(BASE / "full")) for p in c)
        or sum(str(p).startswith(str(ROOT)) for p in c) < 2
    ):
        raise ValueError("expected separate policy")
    return c, e


def stamp(k):
    if k != KEY:
        raise ValueError(k)
    x = primary_stamp("full")
    x.update(
        key=k,
        source=digest(ROOT / "full/step176/scratch.pt"),
        files={str(redirect(f)): digest(redirect(f)) for f in x["files"]},
        extra=digest(Path(__file__)),
    )
    return x


def check():
    from g26_eval import identity
    from g110_train import PARENT

    path = ROOT / "full"
    meta = json.loads((path / "complete.json").read_text())
    log = path / "train.jsonl"
    if (
        meta["files"] != sources(KEY)
        or meta["log"] != digest(log)
        or meta["weights"] != identity(path / "step176")
        or meta["tensor"] != digest(path / "step176/scratch.pt")
    ):
        raise ValueError("changed model")
    records = list(map(json.loads, log.read_text().splitlines()))
    original = list(
        map(json.loads, (BASE / "full/train.jsonl").read_text().splitlines())
    )
    if len(records) != 24 or records[0]["source"] != identity(PARENT):
        raise ValueError("wrong origin")
    counts = Counter()
    flat = Counter()
    for a, b in zip(records, original, strict=True):
        if (
            not 0 <= a["maxerr"] <= 5e-4
            or a["step"] != b["step"]
            or a["steps"] != b["steps"]
        ):
            raise ValueError("changed budget")
        for x, y in zip(a["paired"], b["paired"], strict=True):
            if x[:5] != y[:5] or x[-1] != y[-1] or x[1] in TEST:
                raise ValueError("different starting position")
        for z in a["all_forks"].values():
            counts.update(z)
        for m in a["outcomes"]:
            v = [x[0] + x[1] for x in m["values"]]
            flat[m["hero"]] += int(max(v) - min(v) <= 1e-7)
    return {
        "model": meta,
        "forks": counts,
        "flat": flat,
        "maxerr": max(a["maxerr"] for a in records),
    }


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    elif sys.argv[1] == "verify":
        (ROOT / "verified.json").write_text(encode(check()))
    else:
        raise ValueError("train or verify")
