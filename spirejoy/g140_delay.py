"""Independent paired check of immediate vs sampled first use, followed to termination."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g129_startup as probe
import g140_play as play
from g26_eval import encode
from g65_panel import paired
from joyrm.post127 import evaluate
from v8_collect import digest

START = Path("results/graph140-startup.json")
STREAMS = range(140980000, 140980032)


def plan(item):
    s = item["opening"]
    record = item["first"]
    ids = probe.vocab()
    with (
        TemporaryDirectory() as tmp,
        patch.multiple(probe.data, old=play, BIN=play.BIN),
    ):
        file = Path(tmp) / "state"
        g = probe.data.trace("Silent", s, file)
        j = next(
            i
            for _, _, opts, a, i in g["picks"]
            if opts[a][0] == 17 and probe.name(ids[opts[a][1]][1]) == probe.CARD
        )
        for row in probe.decode(file):
            i, n = row["index"], row["n_classes"]
            if i <= j or row["dtype"] != 1 or n < 2:
                continue
            options = row["cat"][row["cls_tok"], 17]
            matches = [
                a
                for a, k in enumerate(row["cls_kind"])
                if k in (1, 2) and probe.name(ids[options[a]][1]) == probe.CARD
            ]
            if matches:
                (action,) = matches
                b = probe.offset(g, i, True)
                p = probe.softmax(np.asarray(row["logits"], dtype=float))
                if (
                    n != record["legal"]
                    or abs(p[action] - record["after_search"]) > 1e-7
                    or probe.observe(g["bosses"][str(b)]) != record["original"]
                ):
                    raise ValueError("different first legal use")
                rng = np.random.default_rng(s + 140980000)
                for stream in STREAMS:
                    yield (
                        s,
                        stream,
                        g["trace54"][:i],
                        b,
                        n,
                        action,
                        int(rng.choice(n, p=p)),
                    )
                return
        raise ValueError("missing first use")


def one(job):
    s, stream, history, b, n, a, control = job
    rows = []
    for key in (a, control):
        c, e = play.settings("joint", "Silent", s, False)
        prefix = [*history, [1, key, n]]
        e.update(
            SPIRE_TRAIL54="1",
            SPIRE_PREFIX62=encode(prefix),
            SPIRE_STREAM=str(stream),
            SPIRE_SAMPLE122=str(stream * 1000000007 + s),
        )
        g = json.loads(play.execute(c, e).stdout)
        if (
            g["trace54"][: len(prefix)] != prefix
            or g["restart62"] != len(prefix)
            or g["practice"]
            or g["retry"]
            or "cap" in g
        ):
            raise ValueError("bad branch")
        fight = g["bosses"][str(b)]
        obs = probe.observe(fight)
        if key == a and not obs["installed"]:
            raise ValueError("did not activate")
        v = evaluate(g["bosses"], b, g["won"], fight["act"])
        rows.append(
            Counter(
                clear=obs["cleared"],
                score=obs["battle_score"],
                auto=obs["marked_auto"],
                three=0.4 * v[1] + 0.6 * v[4],
                passage=v[7],
                wins=v[6],
            )
        )
    return s, rows


def main(workers):
    doc = json.loads(START.read_text())
    if doc["actors"]["joint"] != play.stamp("joint"):
        raise ValueError("changed policy")
    items = [item for item in doc["runs"] if item["first"]]
    result = {item["opening"]: [Counter(), Counter()] for item in items}
    jobs = [job for item in items for job in plan(item)]
    if len(jobs) != len(result) * len(STREAMS):
        raise ValueError("missing exposures")
    with ProcessPoolExecutor(workers) as pool:
        for i, (s, rows) in enumerate(pool.map(one, jobs), 1):
            for counter, m in zip(result[s], rows, strict=True):
                counter.update(m)
            if i % len(STREAMS) == 0:
                print(i, flush=True)
    diff = {
        k: paired([(a[k] - b[k]) / len(STREAMS) for a, b in result.values()])
        for k in rows[0]
    }
    print(diff)
    paths = [
        START,
        "g140_delay.py",
        "g140_play.py",
        "g129_startup.py",
        "g128_data.py",
        "g65_panel.py",
        "joyrm/post127.py",
    ]
    out = {
        "source": {str(p): digest(Path(p)) for p in paths},
        "actors": doc["actors"],
        "streams": list(STREAMS),
        "totals": {str(k): v for k, v in result.items()},
        "delta": diff,
    }
    Path("results/graph140-delay.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
