"""Validate matched continuations and separate training labels from deployment checks."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g7_run import audit
from g11_eval import wait_for
from g15_data import payment
from g16_overlap import PACKAGE
from g17_data import split_rows
from g21_collect import (
    BASE,
    ROLES,
    ROOT,
    TRAIN,
    choose,
    digest,
    read,
    write,
)
from g21_collect import OUT as PREV
from g21_data import check_tail
from g22_sample import SAMPLES, protocol, verify
from joyrm.joy17 import Joy17RewardModel
from prism_cache import stream
from v9_data import decode

RESULT = Path("results/graph22-samples.json")


def rng_states(h, s, idx):
    if h not in ROLES or list(idx) != sorted(set(idx)):
        raise ValueError("unexpected role or menus")
    rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
    states = {
        (i, r): next(rng)
        for reps in (range(1, 3), range(3, 9))
        for i in idx
        for r in reps
    }
    if len(set(states.values())) != 8 * len(idx):
        raise ValueError("stream collision")
    return states


def tails(lines, rows):
    # Use the same reservoir size and ordering checks as the two-stream sampler.
    # split_rows only yields ids 1 and 2, so mark all nonfactual branches
    # temporarily, then return the untouched originals in cursor order.
    copies = [{**b, "fork": [0, 0, int(bool(b["fork"][2])), 0, 0]} for b in lines]
    for b, (copy, part) in zip(
        (b for b in lines if b["fork"][2]), split_rows(copies, rows), strict=True
    ):
        if b["start"] != copy["start"] or b["end"] != copy["end"]:
            raise ValueError("mismatched continuation")
        yield b, part


def label(h, s, judge, src, config):
    key = f"{h}-{s}"
    path = SAMPLES / (key + ".gz")
    wait_for(path)
    prefix, *base = read(PREV / "start" / path.name)
    natural, *lines = read(path)
    idx = choose(prefix, h, s)
    if prefix != natural:
        raise ValueError("wrong prefix")
    verify(natural, lines, base, idx)
    rng = rng_states(h, s, idx)
    counts = Counter(starts=1, roots=len(idx))
    y = {int(i): np.full((9, len(a[0]), 3), np.nan) for i, a in src["roots"].items()}
    for i, a in src["roots"].items():
        y[int(i)][:2] = a
    for b, rows in tails(lines, decode(path.with_suffix(".tail"))):
        i, _, r, j, n = b["fork"]
        if r == 9:
            audit(b, config)
            if any(int(np.argmax(q["logits"])) != q["a"] for q in rows):
                raise ValueError("nongreedy action in audit stream")
            counts.update(
                greedy=1, greedy_wins=int(b["won"]), greedy_caps=int(bool(b.get("cap")))
            )
        else:
            counts["menus"] += check_tail(b, rows, rng[i, r])
            counts.update(
                new_branches=1,
                new_wins=int(b["won"]),
                new_caps=int(bool(b.get("cap"))),
                sampled_moves=len(rows),
            )
        if n != y[i].shape[1] or not np.isnan(y[i][r - 1, j]).all():
            raise ValueError("extra observation")
        y[i][r - 1, j] = payment(b, judge)
    if (
        not all(np.isfinite(a).all() for a in y.values())
        or counts["new_branches"] != 6 * counts["greedy"]
    ):
        raise ValueError("missing action or return")
    return (
        counts,
        [digest(path), digest(path.with_suffix(".tail"))],
        {str(i): a[:8].tolist() for i, a in y.items()},
        {str(i): a[8].tolist() for i, a in y.items()},
    )


def metadata():
    return {
        "script": digest(Path(__file__)),
        "reward": digest(PACKAGE),
        "files": {
            k: digest(SAMPLES / (k + ".json"))
            for k in ("plan", "inputs", "train", "greedy")
        },
    }


def validate():
    if (
        protocol() != json.loads((SAMPLES / "plan.json").read_text())
        or metadata() != json.loads(RESULT.read_text())["source"]
    ):
        raise ValueError("stale continuation data")


def main(small):
    if json.loads((SAMPLES / "plan.json").read_text()) != protocol():
        raise ValueError("wrong protocol")
    labels = json.loads((PREV / "start/labels.json").read_text())
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    judge = Joy17RewardModel()
    train, greedy, hashes = {}, {}, {}
    totals = {h: Counter() for h in ROLES}
    for s in TRAIN[:1] if small else TRAIN:
        for h in ROLES:
            key = f"{h}-{s}"
            c, hashes[key], train[key], greedy[key] = label(
                h, s, judge, labels[key], cfg
            )
            totals[h].update(c)
            print(key, c["new_branches"], c["greedy"], flush=True)
    print(totals, flush=True)
    if small:
        return
    wait_for(SAMPLES / "inputs.json")
    if json.loads((SAMPLES / "inputs.json").read_text()) != hashes:
        raise ValueError("sample digest changed")
    write(SAMPLES / "train.json", train)
    write(SAMPLES / "greedy.json", greedy)
    write(RESULT, {"source": metadata(), "stats": totals})


if __name__ == "__main__":
    main("--small" in sys.argv)
