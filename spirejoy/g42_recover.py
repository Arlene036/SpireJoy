"""Resume an interrupted read-only evaluation via a separate verified staging file."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import encode
from g42_eval import OUT, POLICIES, REGISTRY, file, jobs, lock, read, replay
from v8_collect import digest


def resume(key, n):
    dest = file(key)
    if dest.exists():
        read(key)
        return
    expected = lock(key)
    lines = dest.with_suffix(".partial").read_bytes().splitlines(keepends=True)
    if not lines or json.loads(lines[0]) != expected:
        raise ValueError("unknown partial")
    previous = [json.loads(t) for t in lines[1:] if t.endswith(b"\n")]
    queue = jobs(key)
    if [(key, r["hero"], r["opening"]) for r in previous] != queue[: len(previous)]:
        raise ValueError("unexpected job order")
    if key in REGISTRY:
        raise ValueError("registered actor")
    REGISTRY[key] = POLICIES[key]
    try:
        with TemporaryDirectory(dir=OUT) as tmp, ThreadPoolExecutor(n) as pool:
            for i in sorted(
                set(range(0, len(previous), 100))
                | set(range(max(0, len(previous) - 3), len(previous)))
                | {j for j, r in enumerate(previous) if r["cap"]}
            ):
                if encode(previous[i]) != encode(replay(queue[i])):
                    raise ValueError("existing rows do not replay")
            print("verified prefix", len(previous), flush=True)
            rest = list(pool.map(replay, queue[len(previous) :]))
            for j, row in enumerate(rest, len(previous)):
                if row["cap"] and encode(row) != encode(replay(queue[j])):
                    raise ValueError("invalid capped rollout")
            if expected != lock(key) or len(previous) + len(rest) != len(queue):
                raise ValueError("changed evaluation")
            stage = Path(tmp) / "rows"
            with stage.open("x") as f:
                for row in (expected, *previous, *rest):
                    print(encode(row), file=f)
            try:
                os.link(stage, dest)
            except FileExistsError:
                if digest(stage) != digest(dest):
                    raise ValueError("conflicting completions") from None
            read(key)
            print("completed", digest(dest), flush=True)
    finally:
        del REGISTRY[key]


if __name__ == "__main__":
    resume(sys.argv[1], int(sys.argv[2]))
