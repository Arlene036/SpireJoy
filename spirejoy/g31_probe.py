"""Factual equivalence with the frozen runner on development openings."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect as old
from g31_rollout import PRE, collect


def probe(job):
    tmp, h, s = job
    f = tmp / f"{h}-{s}"
    sweep = s % 4 == 0
    a, b = old(PRE, h, s, STREAM, f, sweep, arm="settled")
    p, q, d = collect(PRE, h, s, STREAM, f, sweep, True)
    if p != a or len(q) != len(b):
        raise ValueError("different episode")
    for x, y in zip(b, q, strict=True):
        for k, v in x.items():
            if isinstance(v, np.ndarray):
                if not np.array_equal(v, y[k]):
                    raise ValueError(k)
            elif v != y[k]:
                raise ValueError(k)
    d.update(
        episodes=1,
        panels=sum("tactics" in r for r in q),
        sweeps=sum("branches" in r for r in q),
    )
    return d


def main():
    data = {"policy": identity(PRE)}
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(5) as pool:
        for h in HEROES:
            data[h] = sum(
                pool.map(
                    probe, [(Path(tmp), h, s) for s in range(121000000, 121000128)]
                ),
                Counter(),
            )
            print(h, data[h], flush=True)
    Path("results/graph31-probe.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    main()
