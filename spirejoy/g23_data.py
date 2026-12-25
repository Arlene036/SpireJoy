"""Audit mixed-policy suffixes with the actor's original RNG and independent terminal judge."""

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
from g21_collect import BASE, ROLES, ROOT, TRAIN, choose, digest, read, verify, write
from g21_collect import OUT as PREV
from g21_data import check_tail
from g22_data import rng_states
from g23_sample import HYBRIDS, OUT, protocol
from joyrm.joy17 import Joy17RewardModel
from prism_cache import draw, stream
from v9_data import decode

RESULT = Path("results/graph23-samples.json")


def voluntary(k, row):
    if k not in HYBRIDS:
        raise ValueError("unknown tower")
    return bool(row["is_combat"]) == (k == "combat")


def check(k, game, rows, initial, cfg):
    free = [q for q in rows if voluntary(k, q)]
    for q in rows:
        if not voluntary(k, q) and q["a"] != int(np.argmax(q["logits"])):
            raise ValueError("greedy drift")
    if k == "build":
        check_tail(game, free, initial)
    else:
        audit(game, cfg)
        random = stream(initial)
        ticks = [next(random) for _ in range(game["end"] - game["start"])]
        for q in free:
            if q["a"] != draw(q["logits"], ticks[q["index"] - game["start"]]):
                raise ValueError("combat stream drift")
    return Counter(
        sampled=len(free), greedy=len(rows) - len(free), drafts=len(game["picks"])
    )


def label(k, h, s, g, judge, cfg):
    path = OUT / k / f"{h}-{s}.gz"
    wait_for(path)
    n, *lines = read(path)
    idx = choose(g, h, s)
    if g != n:
        raise ValueError("different natural prefix")
    verify(g, lines, idx)
    rng = rng_states(h, s, idx)
    count = Counter(starts=1, replays=len(idx))
    y = {}
    for branch, rows in split_rows(lines, decode(path.with_suffix(".tail"))):
        i, _, r, a, m = branch["fork"]
        count.update(check(k, branch, rows, rng[i, r], cfg))
        count.update(
            continuations=1, wins=int(branch["won"]), caps=int(bool(branch.get("cap")))
        )
        q = y.setdefault(i, np.full((2, m, 3), np.nan))
        if not np.isnan(q[r - 1, a]).all():
            raise ValueError("duplicate action")
        q[r - 1, a] = payment(branch, judge)
    if set(y) != set(idx) or any(not np.isfinite(v).all() for v in y.values()):
        raise ValueError("incomplete coverage")
    return (
        count,
        [digest(path), digest(path.with_suffix(".tail"))],
        {str(i): v.tolist() for i, v in y.items()},
    )


def metadata():
    return {
        "script": digest(Path(__file__)),
        "reward": digest(PACKAGE),
        "files": {
            k: digest(OUT / (k + ".json")) for k in ("plan", "inputs", "returns")
        },
    }


def validate():
    if (
        json.loads((OUT / "plan.json").read_text()) != protocol()
        or json.loads(RESULT.read_text())["source"] != metadata()
    ):
        raise ValueError("changed data")


def main(small=False):
    if json.loads((OUT / "plan.json").read_text()) != protocol():
        raise ValueError("wrong inputs")
    judge = Joy17RewardModel()
    cfg = json.loads((ROOT / BASE / "relation.json").read_text())
    totals = {k: {h: Counter() for h in ROLES} for k in HYBRIDS}
    hashes, results = {}, {}
    for s in TRAIN[:1] if small else TRAIN:
        for h in ROLES:
            name = f"{h}-{s}"
            g = read(PREV / "start" / (name + ".gz"))[0]
            for k in HYBRIDS:
                key = k + "/" + name
                stats, hashes[key], results[key] = label(k, h, s, g, judge, cfg)
                totals[k][h].update(stats)
                print(key, stats, flush=True)
    if small:
        return
    wait_for(OUT / "inputs.json")
    if hashes != json.loads((OUT / "inputs.json").read_text()):
        raise ValueError("changed inputs")
    write(OUT / "returns.json", results)
    write(RESULT, {"source": metadata(), "totals": totals})
    validate()


if __name__ == "__main__":
    main("--small" in sys.argv)
