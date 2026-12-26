"""Evaluate once for byte-identical bundles. Also verify identity at sampled openings."""

import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import encode
from g39_challenge import run as challenge
from g39_design import OUT
from g39_eval import file, lock, read, replay, run


def compare(k, n):
    if k == "pre":
        raise ValueError(k)
    if lock(k) == lock("pre"):
        for rep in (False, True):
            data = read("pre", rep)
            sample = [
                ((k, h, r["opening"]), r)
                for h, rows in data.items()
                for r in rows[::100]
            ]
            with ThreadPoolExecutor(n) as pool:
                for old, new in zip(
                    (r for _, r in sample),
                    pool.map(replay, [j for j, _ in sample]),
                    strict=True,
                ):
                    if encode(old) != encode(new):
                        raise ValueError("different replay")
            dest = file(k, rep)
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(file("pre", rep).read_bytes())
            if read(k, rep) != data:
                raise ValueError("different evaluation")
        print(k, "verified identical", flush=True)
        return
    for rep in (False, True):
        run(k, n, rep)
    if not (OUT / f"challenge-{k}.json").exists():
        challenge(k, n)


if __name__ == "__main__":
    compare(sys.argv[1], int(sys.argv[2]))
