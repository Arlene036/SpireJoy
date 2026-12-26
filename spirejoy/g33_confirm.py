"""Independent replication of three-way agreement, frozen actor and two test streams."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g33_design import OUT
from g33_probe import lock, trace
from v8_collect import digest

# Chosen after the exploratory 128-menu split. None overlap the primary evaluation.
CONFIRM = range(123630000, 123630192)


def spec():
    return {**lock(), "script": digest(Path(__file__))}


def main(workers):
    target = OUT / "confirmation.json"
    data = spec()
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            data[h] = [v for v in pool.map(trace, [(h, s) for s in CONFIRM]) if v]
            print(h, len(data[h]), sum(v["n"] for v in data[h]) * 5, flush=True)
    if any(data[k] != v for k, v in spec().items()):
        raise ValueError("changed during replication")
    with target.open("x") as f:
        f.write(encode(data))


if __name__ == "__main__":
    main(int(sys.argv[1]))
